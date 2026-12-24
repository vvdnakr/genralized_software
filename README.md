# PLC communication (snap7) - separate from the socket communication

## Install
1. Close Vision Suite. Copy all .py files next to `ui_pyqt6_improved.py`.
2. `pip install python-snap7`
3. `python apply_plc_patch.py --check`, then `python apply_plc_patch.py`
   (backup: `ui_pyqt6_improved.py.bak_plc`)

It needs the version of the program that has the earlier updates of this
chat. If a place does not fit, nothing is changed and it says which one.

## Use
Open a model -> Station tools -> **PLC**.
1. Connection, once for all models: IP, port, rack, slot, **DB number**.
   Optional: heartbeat word, model select word (empty = not used).
2. This model: **+ Add** a trigger or receiver, type word and value.
   "Add rows for all scenes" makes the rows; change the numbers.
3. Save, then Switch PLC ON.

Trigger  = the PLC writes: word = value -> starts a scene, several scenes,
all scenes, or the QR reading. ACK word and value are optional.

Receiver = the PC writes: result of a scene, an area, a group of areas or the
model; text read by an area; barcode; QR OK/NG; MES failed; model number.
Empty OK or NG box = nothing is sent. "only if this is OK" = sent only when
that area is OK.

## Order of one test
trigger -> old results of that scene 0 -> ACK -> test -> texts -> results.
A trigger during a running test waits (no ACK yet) and runs next. If the PLC
takes it back before, it is not tested. A trigger held high tests once.

## Simulator
In the PLC window: **Start PLC simulator**, Save, Switch PLC ON.
Or alone: `python plc_sim.py --port 1102 --models models`
Its buttons and table come from the signals saved in the program.
For the real PLC put its IP and port (102) back and Save.

## Real S7-1200 / 1500 (TIA Portal)
- CPU: "Permit access with PUT/GET communication" ON
- DB: "Optimized block access" OFF
- S7-1200/1500: rack 0, slot 1
- text length in the window = the STRING length in the DB

## Files
`models/plc_global.yaml` (connection), `models/heads/<model>/plc.yaml`
(signals), `models/comm_logs/plc_<date>.log`
