# Vision Suite - Remote access

You open a web page on your PC or phone and use Vision Suite on the station.

    your browser  --https-->  server  <--https--  Vision Suite on the station

The server passes the data on. It stores nothing and never receives the remote password. The screen and everything typed do pass through it, so use a server you trust.
Get the permission of the site owner and their IT first.

## 1. Which server?

| | Server on this PC | Cloud or other server |
|---|---|---|
| Runs on | the station itself, started by Vision Suite | Render.com, Amazon, another PC of yours ... |
| Works | in the same network or VPN. From other networks only when IT makes it reachable | from any network with internet |
| To type | nothing | address and server key |

## 2. Vision Suite on the station

1. Copy `remote_access.py`, `remote_access_ui.py`, `apply_remote_patch.py` and the folder `server` next to `ui_pyqt6_improved.py`.
2. Run `python apply_remote_patch.py` once (not needed for an update). Start the program again.
3. The first time the program asks "Use this station from another place?". Later: Master -> Remote access.
4. Choose the server, a station name and a password. Choose how long: hours, days or without a time limit. Save. The status must say "ready".

After that nothing has to be started by hand: Vision Suite connects by itself at every start, until the time is over. Vision Suite must be running.

- **Every station needs its own station name.** Two programs with the same name cannot be connected at the same time.
- "Start this time again from now" gives the full time again. Changing something else does not change the end.
- "The remote user may take control without anybody at the station": only when nobody can be hurt or disturbed at the machine.
- A lost connection comes back by itself. Within 3 minutes the user also gets control back.

## 3. Server on this PC

It uses port 8443 (or the next free one, then always the same). Open this port in the firewall of the station PC, for example `sudo ufw allow 8443/tcp`. The address for your browser is shown in the settings. The browser warns once, because the server made its certificate itself.
Its key and certificate are in `models/remote_server/` - keep this folder private.

The server can also run on another PC: `python3 vision_relay.py --local` shows what to type under "Cloud or other server".

## 4. Cloud server

**Render.com, free for trials** (limits checked 24 December 2026)

1. Make a new, private GitHub repository with only the files `vision_relay.py` and `Dockerfile`. Never put a key or password in it.
2. In Render: New -> Web Service -> choose the repository. Language Docker, region Singapore, instance type Free.
3. Environment: add `RELAY_KEY`, a long secret. Make one with
   `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`
4. Deploy. The address (`https://....onrender.com`) must show the login page. Use this address and key at the station; leave the fingerprint empty.

Free limits: 5 GB per month, about 20 to 25 hours with "Save data" or 3 to 4 hours with "Normal". Without a payment card it stops until next month when it is used up. Render says free services are not for production.
(`render.yaml` does the same as steps 2 and 3 through New -> Blueprint, but may ask for a card.)

**Other container hosts:** deploy the `server` folder, set `RELAY_KEY`, port 8080, health check `/healthz`, WebSockets allowed, exactly ONE instance.

## 5. More than one place

- One customer or company: one server for all its stations, each with its own station name and password.
- Different customers: a separate server and key for each. Stations of one server share its key.

## Zoom, phone and keyboard

- **Zoom:** the buttons - and +, two fingers on a phone, Ctrl + mouse wheel on a computer. "Fit" shows everything, "Fill" fills the window. When zoomed, the station sends only that piece, in full sharpness.
- **What a drag does:** "Mouse" = drag with the mouse (draw areas, sliders). "Move view" = move the zoomed picture. "Scroll" = scroll lists. A tap or click always clicks.
- **Phone:** tap = click, two taps = double click, long press = right click.
- **Typing on a phone:** take control, tap the field on the picture, then press "Keyboard". Esc, Tab, Ctrl, arrows and Delete are in the row above the phone keyboard.

## Working remotely

- **Looking only:** production goes on as normal.
- **Take control:** somebody at the station presses "Allow control". To work without anybody there, switch this off in the settings.
- **In control, no signals go to the machine** (socket and PLC). A machine that waits for a result will wait. A part that is being checked must finish first.
- MES is NOT blocked. Do not scan real serial numbers while you test.
- "Stop remote" on the station ends it at once.
- Files you send are saved in `remote_files/` next to the program.
- Master mode opened remotely is closed 2 minutes after the session, when no window is open.
- 5 wrong passwords: nobody can log in for 15 minutes.
- Log: `models/comm_logs/remote_<date>.log`

Change the default passwords of Vision Suite before you switch this on. Never upload `models/remote_access.json`, `models/remote_server/` or `relay_data/` to GitHub.

## Undo

Copy `ui_pyqt6_improved.py.bak_remote` back over `ui_pyqt6_improved.py`.
