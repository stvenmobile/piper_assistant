# Quantum tools

The small, fixed menu of things Piper may ask **Quantum** to do. Piper (on the Jetson) never gets a shell on
Quantum: she can only call these endpoints, with a shared token, and every call is logged.

| Endpoint | What it does | Piper says it when you ask |
|---|---|---|
| `GET /backup/status` | last backup (from `backup.ps1`'s status file) + whether one is running | "When was the last backup?" "Did the backup run?" |
| `POST /backup/run` | starts the backup task now (not if one is running or was just started) | "Back up now." "Run a backup." |
| `GET /health` | `{"ok": true}` | - |

**Safety**
- Runs as you, not as an administrator. It can only start the backup task, which runs a fixed script.
- Token required on every call (`Authorization: Bearer ...`); wrong token -> 401. Anything not on the menu -> 404.
- Windows firewall: port 8790, home network only (or only the Jetson, see below).
- Audit log: `%LOCALAPPDATA%\QuantumTools\audit.log` - every call, who, what, the result.
- "Back up now" needs no approval: it only reads Quantum and adds a snapshot to the append-only backups.

## Install (Quantum)

1. **Python 3** from python.org (with the `py` launcher) if it isn't installed.
2. **Let you start the backup task** - re-run the backup installer once (it now grants this), elevated:
   ```powershell
   cd E:\Projects\piper_assistant\deploy\backup\quantum
   powershell -ExecutionPolicy Bypass -File .\install-task.ps1
   ```
3. **Install the service**, elevated:
   ```powershell
   cd E:\Projects\piper_assistant\deploy\quantum-tools
   powershell -ExecutionPolicy Bypass -File .\install.ps1
   ```
   Only the Jetson may connect: add `-AllowFrom <Jetson IP>`. It starts now and at every sign-in, and prints
   the token.
4. **Test it** (any PowerShell; paste the token):
   ```powershell
   $t = "<token>"
   Invoke-RestMethod http://localhost:8790/backup/status -Headers @{ Authorization = "Bearer $t" }
   ```

## Connect Piper (Jetson)

Add the token to `piper_assistant/.env` (git-ignored) and restart Piper:
```
QUANTUM_TOOLS_TOKEN=<token from install.ps1>
```
Piper's log then shows `[Quantum] tools at http://192.168.1.150:8790`. A different address:
`PIPER_QUANTUM_TOOLS_URL` in `.env`, or `quantum_tools.url` in `config.yaml`.

## Notes

- Quantum must be on and signed in for Piper to reach the service (the 4 AM backup doesn't need it).
- Change the token: delete `%LOCALAPPDATA%\QuantumTools\token.txt`, re-run `install.ps1`, update `.env`.
- Stop it: `Stop-ScheduledTask "Quantum Tools (Piper)"`; remove: `Unregister-ScheduledTask "Quantum Tools (Piper)"`
  and the firewall rule of the same name.
