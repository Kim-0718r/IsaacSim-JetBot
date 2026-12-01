# MacBook -> Windows PC -> Isaac Sim 6.2 Standalone

VS Code Remote SSH is used to edit and control the code on the Windows PC.
The Isaac Sim GUI is sent separately to the Mac with NVIDIA's WebRTC
Streaming Client. X11 forwarding is not used.

## Why the SSH-safe launcher is required on Windows

Windows OpenSSH runs commands in service session 0. Isaac Sim can initialize
CUDA and RTX there, but the NVST WebRTC encoder cannot create its video window
and reports `NVST_DISCONN_SERVER_VIDEO_ADAPTER_CREATE_WINDOW_FAILED`.

The `start_remote.bat` command therefore starts a scheduled task configured
with `InteractiveToken`. Isaac Sim then runs in the already logged-in Windows
console session, where the NVIDIA video adapter is available.

The Windows user must remain signed in. Locking the PC is normally fine, but
signing out ends the interactive session. Avoid opening/disconnecting an RDP
session while Isaac Sim is running because RDP can replace the graphics session.

## 1. Connect VS Code from the Mac

Both computers must be signed in to the same Tailscale network.

```text
Host home-isaac
    HostName 100.100.191.1
    User tomo7
```

Put the block above in the Mac's `~/.ssh/config`, verify it with
`ssh home-isaac`, then use **Remote-SSH: Connect to Host...** in VS Code.

## 2. Start and stop from the Mac/SSH session

Open this folder in the remote VS Code window:

```text
C:\Users\tomo7\Desktop\kimstudy\IssacSim_Standalone
```

Use **Terminal -> Run Task**:

- `Isaac Sim: START current Python file (SSH-safe)`
- `Isaac Sim: START default my_application.py (SSH-safe)`
- `Isaac Sim: STATUS / LOG`
- `Isaac Sim: STOP`

Or use the terminal:

```powershell
# Default file: my_application.py
.\start_remote.bat

# Any Python file inside this project
.\start_remote.bat .\my_new_example.py

.\status_remote.ps1
.\stop_remote.bat
```

Wait about 40-90 seconds, then check the status log for
`Isaac Sim Standalone + WebRTC is ready.`

Do not run `run_my_application.bat` directly through SSH. Direct execution is
only for a terminal on the physical Windows desktop.

## Running a newly created `.py` file

Keep the new file anywhere under this project folder. In VS Code, open that
`.py` file so it is the active editor, then run:

```text
Terminal -> Run Task -> Isaac Sim: START current Python file (SSH-safe)
```

The selected path is saved to `.isaac_launch.json`, and the scheduled task
launches that file in the Windows interactive graphics session. You do not
need to edit any BAT file or recreate the scheduled task.

Every standalone script must create `SimulationApp` before importing modules
such as `omni.*` or other `isaacsim.*` packages. To switch scripts, run the
STOP task first, open the other Python file, and run START again.

## 3. Show the GUI on the Mac

Install the macOS **Isaac Sim WebRTC Streaming Client** that matches Isaac
Sim 6.2. Connect to:

```text
Server: 100.100.191.1
Port:   49100
```

The server uses TCP 49100 for signaling and UDP 47998 for media. Keep those
ports private to Tailscale. The WebRTC endpoint itself has no authentication
or encryption, so do not expose it directly to the public Internet.

## Troubleshooting

- Black screen: run `.\status_remote.ps1`. The log must contain the ready
  message and must not contain `CREATE_WINDOW_FAILED`.
- `NVST_R_BUSY`: only one client is supported. Close the previous Mac client,
  wait a few seconds, and reconnect (or use View -> Reload in the client).
- Connection timeout: allow `kit.exe`/Isaac Sim through Windows Firewall for
  the Tailscale/private profile and verify TCP 49100 plus UDP 47998.
- Wrong IP: run `ipconfig` on Windows and use the current Tailscale IPv4.
- Stop the server with `.\stop_remote.bat`; do not launch a second streaming
  process while the first one is still running.
