# Component 7 — Interactive fault-injection demo

> Assignment §4.7 / Deliverable #9. Single-click fault triggers, full edge → agent pipeline response, persisted to the dashboard's JSONL feed for live inspection.

_Generated_: 2026-12-07T13:32Z

_Events appended to_: `../docker-fresh-events/registry-accepted-demo.jsonl` (the dashboard picks them up on the next 🔄 Refresh)

## How to drive it interactively

1. `python -m uvicorn api.edge_service:app  --host 127.0.0.1 --port 8000`
2. `python -m uvicorn api.agent_service:app --host 127.0.0.1 --port 8001`
3. `streamlit run dashboard/app.py`
4. Open the sidebar's **🔥 Fault injection (demo)** expander → pick system / fault / operating condition / seed → click **Inject fault**.
5. The success banner appears at the top of the main pane; the new event also lands in the 'Event timeline' and 'Event detail' tabs.

## Scripted reproduction (this report)

```powershell
python scripts/demo_fault_injection.py
```

## Headline outcomes

| # | Scenario | Severity | Urgency | Edge ms | Agent ms | Knowledge sources | OK |
| ---: | --- | --- | --- | ---: | ---: | ---: | :---: |
| 1 | PV inverter fault (critical) — full pipeline | `critical` | `immediate` | 35.51 | 14 | 3 | ✅ |
| 2 | PV partial shading (warning) — full pipeline | `warning` | `scheduled` | 8.21 | 12 | 3 | ✅ |
| 3 | BESS thermal anomaly (critical) — full pipeline | `critical` | `immediate` | 9.17 | 10 | 3 | ✅ |
| 4 | PV normal — agent skipped (edge-only response) | `monitor` | `—` | 23.65 | — | 0 | ✅ |
| 5 | PV critical fault with skip_agent=True (graceful degradation) | `critical` | `—` | 25.82 | — | 0 | ✅ |

## Per-scenario detail

### 1. PV inverter fault (critical) — full pipeline

- **Input**: `system=PV`, `fault=Inverter_fault`, `op=high_irradiance`, `seed=4242`, `skip_agent=False`
- **Edge classifier output**: fault_class=`Inverter_fault`, severity=`critical`, confidence=`1.0` (edge latency = **35.51 ms**).
- **Agent recommendation** (urgency=`immediate`, confidence=`high`, agent latency = **14.07 ms**, **3** knowledge sources):  
  > [MOCK] Inspect DEMO-PV-INV-001 (PV) for 'Inverter_fault' (critical, conf=1.00) within the next 4 hours. Cite: String Disconnection — Isolation Procedure; PV Normal Operations — Field Checklist.
- `event_id = 152f85ee44514c9fa25e4c2592d262e6`

### 2. PV partial shading (warning) — full pipeline

- **Input**: `system=PV`, `fault=Partial_shading`, `op=high_irradiance`, `seed=13`, `skip_agent=False`
- **Edge classifier output**: fault_class=`Partial_shading`, severity=`warning`, confidence=`0.9998` (edge latency = **8.21 ms**).
- **Agent recommendation** (urgency=`scheduled`, confidence=`medium`, agent latency = **11.86 ms**, **3** knowledge sources):  
  > [MOCK] Inspect DEMO-PV-SHADE-001 (PV) for 'Partial_shading' (warning, conf=1.00) within 1 week. 2 prior alert(s) in last 24 h escalate this case. Cite: String Disconnection — Isolation Procedure; PV Normal Operations — Field Checklist.
- `event_id = c822559213b14c6ba9e5de1caa63dec6`

### 3. BESS thermal anomaly (critical) — full pipeline

- **Input**: `system=BESS`, `fault=Thermal_anomaly`, `op=high_temperature`, `seed=99`, `skip_agent=False`
- **Edge classifier output**: fault_class=`Thermal_anomaly`, severity=`critical`, confidence=`0.9961` (edge latency = **9.17 ms**).
- **Agent recommendation** (urgency=`immediate`, confidence=`high`, agent latency = **10.33 ms**, **3** knowledge sources):  
  > [MOCK] Inspect DEMO-BESS-THERMAL-001 (BESS) for 'Thermal_anomaly' (critical, conf=1.00) within the next 4 hours. 2 prior alert(s) in last 24 h escalate this case. Cite: String Disconnection — Isolation Procedure; BESS Site Fire Response Playbook.
- `event_id = 253e733d891f4250872bcfb69e5825a8`

### 4. PV normal — agent skipped (edge-only response)

- **Input**: `system=PV`, `fault=PV_Normal`, `op=low_irradiance`, `seed=7`, `skip_agent=False`
- **Edge classifier output**: fault_class=`PV_Normal`, severity=`monitor`, confidence=`0.9986` (edge latency = **23.65 ms**).
- Severity `monitor` does not trigger the agent (matches the orchestrator's `AGENT_TRIGGER_SEVERITIES = {warning, critical}`).
- `event_id = 1162586304de4105b5dbede9ff2efe44`

### 5. PV critical fault with skip_agent=True (graceful degradation)

- **Input**: `system=PV`, `fault=String_disconnection`, `op=high_irradiance`, `seed=21`, `skip_agent=True`
- **Edge classifier output**: fault_class=`String_disconnection`, severity=`critical`, confidence=`0.9999` (edge latency = **25.82 ms**).
- **Agent intentionally skipped** (`skip_agent=True`); the dashboard would show alert-only output — demonstrates graceful-degradation UX when LLM is unavailable.
- `event_id = 925bf52ea7ee47ddb3b613b866aebe68`

## Provenance

All raw `OrchestratorEvent` JSON for the runs above is available in `reports/integration/fault_injection_demo.json` and replayed into `../docker-fresh-events/registry-accepted-demo.jsonl`.

