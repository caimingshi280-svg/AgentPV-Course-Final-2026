import argparse
import csv
import io
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen
from zipfile import ZipFile


class RemoteZip(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        anchor = (0, self.position, self.size)[whence]
        self.position = max(0, anchor + offset)
        return self.position

    def read(self, length=-1):
        start = self.position
        end = self.size if length < 0 else min(start + length, self.size)
        if start >= end:
            return b""
        if end - start > 32 * 1024 * 1024:
            raise ValueError("This audit reads ZIP metadata or small selected members only.")
        expected = f"bytes {start}-{end - 1}/{self.size}"
        request = Request(
            f"{self.url}&probe_range={start}-{end - 1}",
            headers={"Range": f"bytes={start}-{end - 1}"},
        )
        with urlopen(request, timeout=30) as response:
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise IOError(f"Unexpected Range response for {expected}")
            data = response.read(end - start + 1)
        if len(data) != end - start:
            raise IOError(f"Wrong response length for {expected}")
        self.position = end
        return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    url = "https://zenodo.org/records/24241343/files/BESS-A.zip?download=1"
    with ZipFile(RemoteZip(url, 996359304)) as archive:
        print("ZIP members:", len(archive.infolist()), flush=True)
        stack = sorted(n for n in archive.namelist() if re.search(r"/SBAU-Summary-[\d-]+\.csv$", n))
        cluster = sorted(n for n in archive.namelist() if re.search(r"/SBCU1/.*/SBCU-Summary-[\d-]+\.csv$", n))
        print("Candidates:", stack[:2], cluster[:2], flush=True)
        date = next(d for d in (n[-14:-4] for n in stack) if any(n.endswith(d + ".csv") for n in cluster))
        chosen = [next(n for n in group if n.endswith(date + ".csv")) for group in (stack, cluster)]
        members = []
        for name in chosen:
            data = archive.read(name)
            for encoding in ("utf-8-sig", "gb18030"):
                try:
                    decoded = data.decode(encoding)
                    break
                except UnicodeError:
                    continue
            rows = list(csv.reader(io.StringIO(decoded)))
            header, samples = rows[0], rows[1:]
            alarm_indexes = {
                column: index for index, column in enumerate(header)
                if "Alarm" in column or column == "FaultFlag"
            }
            alarm_values = {
                column: sorted({row[index].strip() for row in samples if len(row) > index})
                for column, index in alarm_indexes.items()
            }
            members.append({
                "member": name,
                "data_rows": len(samples),
                "columns": header,
                "observed_alarm_values": alarm_values,
            })
            print(name, len(rows), rows[0][:8], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"source": url, "members": members}, ensure_ascii=False, indent=2),
                           encoding="utf-8")


if __name__ == "__main__":
    main()
