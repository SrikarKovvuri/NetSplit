# Reuse the attended WSL connection

This follows the authenticated SSH-control-socket workflow used by the earlier
VLM batching campaign. Authentication stays in the user's terminal; subsequent
uploads, job submissions and polling reuse that connection.

In a local PowerShell terminal, with the Columbia network/VPN available:

    wsl -d Ubuntu -- bash /mnt/d/NetSplit/scripts/auth-wsl.sh

Enter your password and Duo response there. Send only the final line:

    Control socket: /tmp/netsplit-ssh.XXXXXXXX/ctl

Keep Ubuntu WSL running. The connection persists for up to twelve idle hours;
this is an idle timeout, not a guarantee against network loss or laptop sleep.
Set `NETSPLIT_SSH_PERSIST` when invoking the helper to override it (for example,
`NETSPLIT_SSH_PERSIST=4h bash /mnt/d/NetSplit/scripts/auth-wsl.sh` inside Ubuntu).
If the connection expires, authenticate again and inspect existing Slurm jobs
before submitting a replacement. The jobs continue independently of SSH.
The agent first checks the socket with ssh -O check, inspects existing jobs,
container and checkpoint locations, then uploads a frozen source snapshot.
GPU computations occur only inside Slurm allocations.

From PowerShell, a read-only remote command uses:

    @'
    hostname
    squeue -u "$USER"
    '@ | wsl -d Ubuntu -- bash /mnt/d/NetSplit/scripts/ssh-wsl.sh /tmp/netsplit-ssh.XXXXXXXX/ctl

The helper strips carriage returns before remote Bash, preventing Windows
line-ending failures. Never paste passwords or private keys into the chat.
The socket path is temporary connection metadata and should not be committed.

Once the attended campaign and result retrieval are complete:

    ssh -S /tmp/netsplit-ssh.XXXXXXXX/ctl -O exit srk2211@insomnia.rcs.columbia.edu

Run that last command inside Ubuntu WSL. It closes only this temporary SSH
master; submitted Slurm jobs continue independently.
