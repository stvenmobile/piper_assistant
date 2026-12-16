# Off-Quantum backups (restic)

Daily snapshots of **E:\Projects** and **E:\Dropbox** on Quantum, stored on **piper-mind** (192.168.1.102, a VM on the
Proxmox server - a different machine).

```
Quantum (Windows)                                     piper-mind (Linux VM on Proxmox)
  Task Scheduler, 4 AM daily  --restic, encrypted-->  rest-server --append-only
  backup.ps1 (+ "back up now")                        /srv/backup  (its own 40 GB disk)
  status\status.json  <- Piper reads this later       weekly: prune old snapshots + check
```

- **Encrypted** on Quantum before it leaves; piper-mind only ever holds ciphertext.
- **Deduplicated**: each day only the changes are stored.
- **Append-only**: Quantum can add snapshots and read them back, but can never delete or change
  them. Malware or a mistake on Quantum can't wipe the backups. Old snapshots are thinned out only by
  a job on piper-mind.
- **Skipped**: only folders that can't help a restore (`.venv`, caches, `.pio`, `node_modules`) -
  see `quantum/excludes.txt`. `.git` history, `data/`, models and `.env` files are all kept.

Two secrets are involved:

| Secret | What it is | Where it lives |
|---|---|---|
| **Repository password** | encrypts the backups | Quantum `C:\ProgramData\PiperBackup\password.txt`, piper-mind `/etc/restic/quantum-projects.pass`, **and your password manager** |
| **Server password** | lets Quantum log in to rest-server as `quantum` | in Quantum's `repository.txt`; piper-mind keeps only a hash |

> **Save the repository password in your password manager.** If Quantum dies, it's the only way to
> read the backups. Without it they are unrecoverable - by design.

---

## 1. piper-mind: the backup disk

1. In the Proxmox web UI: piper-mind VM -> **Hardware -> Add -> Hard Disk**, 40 GB. No reboot needed.
2. On piper-mind, find the new disk - **40G, no partitions, not mounted**:
   ```bash
   lsblk -o NAME,SIZE,TYPE,MOUNTPOINTS
   ```
   Below it's assumed to be `/dev/sdb`. **Check this carefully: the next step erases the disk you name.**
3. Partition, format and mount it:
   ```bash
   sudo parted /dev/sdb --script mklabel gpt mkpart backup ext4 0% 100%
   sudo mkfs.ext4 -L piper-backup /dev/sdb1
   sudo mkdir -p /srv/backup
   echo 'LABEL=piper-backup /srv/backup ext4 defaults,nofail 0 2' | sudo tee -a /etc/fstab
   sudo systemctl daemon-reload && sudo mount /srv/backup
   df -h /srv/backup          # should show ~40G
   ```

## 2. piper-mind: restic and rest-server

1. A user to run them, and the repository folder:
   ```bash
   sudo useradd --system --home /srv/backup/restic --shell /usr/sbin/nologin restic
   sudo install -d -o restic -g restic -m 0750 /srv/backup/restic
   ```
2. Install the two programs from their official GitHub releases (Linux amd64 builds):
   - **rest-server**: https://github.com/restic/rest-server/releases - extract `rest-server` to `/usr/local/bin/`
   - **restic**: https://github.com/restic/restic/releases - `restic_<version>_linux_amd64.bz2`,
     `bunzip2` it, then `sudo install -m 0755 restic_<version>_linux_amd64 /usr/local/bin/restic`
   Later updates: `sudo restic self-update` (rest-server: replace the binary and restart the service).
3. The login Quantum will use (`htpasswd` is in apache2-utils). Pick a long random server password and
   note it for step 3.3:
   ```bash
   sudo apt install apache2-utils
   sudo htpasswd -B -c /srv/backup/restic/.htpasswd quantum
   sudo chown restic:restic /srv/backup/restic/.htpasswd && sudo chmod 0640 /srv/backup/restic/.htpasswd
   ```
4. Start the server (from this repo's `deploy/backup/piper-mind/`):
   ```bash
   sudo cp rest-server.service /etc/systemd/system/
   sudo systemctl daemon-reload && sudo systemctl enable --now rest-server
   systemctl status rest-server        # active (running), "append only mode" in the log
   ```

## 3. Quantum: restic and the scheduled backup

1. Download restic for Windows (https://github.com/restic/restic/releases, `restic_<version>_windows_amd64.zip`),
   create `C:\ProgramData\PiperBackup\` and put `restic.exe` in it.
2. In an **elevated** PowerShell, install the task (this also locks the folder down to admins/SYSTEM):
   ```powershell
   cd E:\Projects\piper_assistant\deploy\backup\quantum
   powershell -ExecutionPolicy Bypass -File .\install-task.ps1
   ```
3. Still elevated, create the two settings files. Replace `<server password>` with the one from 2.3:
   ```powershell
   $b = "C:\ProgramData\PiperBackup"
   Set-Content "$b\repository.txt" "rest:http://quantum:<server password>@192.168.1.102:8000/quantum/projects/" -NoNewline
   # a strong random repository password - COPY IT INTO YOUR PASSWORD MANAGER NOW
   $bytes = New-Object byte[] 32; [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
   $pw = [Convert]::ToBase64String($bytes); Set-Content "$b\password.txt" $pw -NoNewline; $pw
   ```
4. Create the repository, then run the first backup through the task (it takes a while the first time):
   ```powershell
   $env:RESTIC_REPOSITORY_FILE = "$b\repository.txt"; $env:RESTIC_PASSWORD_FILE = "$b\password.txt"
   & "$b\restic.exe" init
   Start-ScheduledTask -TaskName "Piper Backup - Projects"
   ```
   When it finishes, `C:\ProgramData\PiperBackup\status\status.json` shows `"ok": true` and the size.

## 4. piper-mind: weekly prune and check

```bash
sudo install -d -m 0750 -o root -g restic /etc/restic
sudo nano /etc/restic/quantum-projects.pass        # paste the repository password from 3.3
sudo chown root:restic /etc/restic/quantum-projects.pass && sudo chmod 0640 /etc/restic/quantum-projects.pass
sudo cp restic-maintenance.service restic-maintenance.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now restic-maintenance.timer
sudo systemctl start restic-maintenance.service && journalctl -u restic-maintenance -n 30   # try it once
```

## Checking and restoring

From Quantum, in an elevated PowerShell with the two `RESTIC_*_FILE` variables set as in 3.4:

```powershell
& "$b\restic.exe" snapshots                                   # list backups
& "$b\restic.exe" ls latest "E:\Projects\piper-watch"         # browse one
# restore one folder from the latest backup into a scratch folder (never over the original)
& "$b\restic.exe" restore latest --target D:\restore-test --include "E:\Projects\piper-watch"
```

**Try a test restore once** after the first backup. A backup is only proven when a restore works.

## Notes

- Backups run at 4 AM local time; if Quantum was off, at the next start. Logs: `C:\ProgramData\PiperBackup\logs`.
- Traffic is plain HTTP on the LAN. The backup data is encrypted by restic regardless; only the server
  login travels in the clear. TLS can be added to rest-server later (`--tls`).
- To back up more folders later, add them to `$Sources` in `backup.ps1` and re-run `install-task.ps1`.
- To change what's skipped, edit `quantum/excludes.txt` and re-run `install-task.ps1`.
