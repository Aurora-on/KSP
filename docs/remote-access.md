# Remote kRPC access over SSH

This page describes how a teammate can use the kRPC server from another
machine without exposing kRPC to the public internet. The KSP kRPC server keeps
its default loopback binding (`127.0.0.1:50000/50001`). The teammate forwards
those two ports through SSH, so the Python tools still connect to
`127.0.0.1` and need no repository configuration change.

```text
teammate Python
  -> teammate 127.0.0.1:50000/50001
  -> SSH local forwarding
  -> host 127.0.0.1:50000/50001
  -> KSP kRPC
```

This is an access procedure, not a task-validation result. The real SSH host
and user are shared out of band and must not be committed.

## Security boundary

kRPC has no authentication or encryption. Do not bind it to `0.0.0.0` or
forward ports `50000/50001` through the router. Only the SSH port is exposed,
and the SSH account is restricted to local port forwarding.

The current host's sshd listens on TCP `16222`, not `22`. Keep that port
unchanged for the tunnel account and expose only that SSH port; do not forward
`50000/50001`.

The SSH account must:

- use key authentication only;
- have no administrator/root privileges;
- have no repository access and no home data beyond `.ssh/authorized_keys`;
- have no interactive shell or SFTP;
- be allowed to forward only to `127.0.0.1:50000` and `127.0.0.1:50001`;
- not be allowed to open remote forwards, agent forwarding or X11 forwarding.

Use one key per teammate and remove the corresponding public key to revoke
access. Only one person should send controls at a time. The reversible
`scripts/doctor.py --control-test` must be explicitly coordinated; it is not
part of a routine remote check.

## Host setup on WSL2

The current development host runs KSP natively on Windows and Python in WSL2.
WSL2 uses mirrored networking with `hostAddressLoopback=true`, so a process in
WSL2 can reach the Windows loopback kRPC server at `127.0.0.1:50000/50001`.
Running `sshd` inside WSL2 gives the forwarding account normal POSIX file
permissions and a `nologin` shell.

If WSL2 mirrored networking is disabled, do not expose kRPC publicly. Recheck
the tunnel target first, or use the Windows OpenSSH fallback described below.

### Create the forwarding-only account

Run these commands in WSL2. Use a dedicated account, not the normal
`administrator` account:

```sh
sudo useradd --create-home --shell /usr/sbin/nologin ksp-tunnel
sudo passwd -l ksp-tunnel
sudo chmod 700 /home/ksp-tunnel

sudo install -d -m 700 -o ksp-tunnel -g ksp-tunnel /home/ksp-tunnel/.ssh
sudo install -m 600 -o ksp-tunnel -g ksp-tunnel teammate.pub \
  /home/ksp-tunnel/.ssh/authorized_keys
```

Do not add `ksp-tunnel` to the `administrator` group or to `sudo`. The current
`/home/administrator` directory is mode `750`, so an unrelated account cannot
traverse it. Do not relax those permissions to make the tunnel work; the tunnel
does not need repository access.

The account's home is used only for `.ssh/authorized_keys`; do not place
repository files there. Its `nologin` shell prevents an interactive session,
and it has no SFTP access. No chroot is needed for a forwarding-only account;
the account never gets a filesystem session.

### Restrict sshd

Add a `Match` block to `/etc/ssh/sshd_config`:

```sshconfig
Match User ksp-tunnel
    PasswordAuthentication no
    KbdInteractiveAuthentication no
    PermitEmptyPasswords no
    PubkeyAuthentication yes
    AuthenticationMethods publickey
    AllowTcpForwarding local
    AllowStreamLocalForwarding no
    PermitOpen 127.0.0.1:50000 127.0.0.1:50001
    PermitTTY no
    PermitTunnel no
    X11Forwarding no
    AllowAgentForwarding no
    GatewayPorts no
    MaxSessions 1
    ForceCommand /usr/sbin/nologin
```

`AllowTcpForwarding local` permits `ssh -L` but not remote forwarding.
`PermitOpen` limits the destination to the two kRPC loopback ports, so the
account cannot act as a general-purpose proxy. `ForceCommand` blocks a shell
even if a client requests one.

Validate and reload the server:

```sh
sudo sshd -t
sudo systemctl restart ssh
# If the WSL distribution does not use systemd:
# sudo service ssh restart
```

Check the effective policy:

```sh
sudo sshd -T -C user=ksp-tunnel,host=localhost,addr=127.0.0.1 \
  | grep -E 'allowtcpforwarding|allowstreamlocalforwarding|permitopen|permittty|permittunnel|forcecommand|gatewayports'
```

Some sshd versions may reject a `nologin` account when it tries to allocate a
session. The forwarding command uses `-N`, so no shell session is requested.
If your version still refuses the connection, test with `ForceCommand` removed
first and keep the account's shell as `nologin`; do not replace the restriction
with an unrestricted login shell. Re-run the read-only doctor after any change.

Only the SSH port belongs in the Windows firewall. The current host uses TCP
`16222`; do not add inbound rules for `50000` or `50001`.

## Teammate client setup

Put this block in the teammate's `~/.ssh/config`. Replace `<ssh-host>`,
`<ssh-port>` (currently `16222` on this host) and the key path with values
shared out of band:

```sshconfig
Host ksp-tunnel
    HostName <ssh-host>
    Port <ssh-port>
    User ksp-tunnel
    IdentityFile ~/.ssh/id_ed25519_ksp
    IdentitiesOnly yes
    ExitOnForwardFailure yes
    ServerAliveInterval 30
    ServerAliveCountMax 3
    LocalForward 50000 127.0.0.1:50000
    LocalForward 50001 127.0.0.1:50001
```

Start the tunnel in a dedicated terminal:

```sh
ssh -N ksp-tunnel
```

`-N` keeps the tunnel open without starting a shell. Leave that terminal
running and verify from a second terminal in the repository:

```sh
.venv/bin/python scripts/doctor.py --output reports/remote-doctor.json
```

The default doctor endpoint remains `127.0.0.1:50000/50001`; the SSH tunnel
forwards those ports to the host. A successful read-only check is enough to
confirm transport. Do not run `--control-test` until the team agrees that one
person is controlling the game.

The repository profiles assume the default ports. If a teammate already has
something on local port `50000` or `50001`, stop the conflicting local process;
do not remap the tunnel unless the local profile is also updated deliberately.

## Troubleshooting

- `Permission denied (publickey)`: check the teammate's public key in
  `/home/ksp-tunnel/.ssh/authorized_keys`, file modes (`700` for `.ssh`, `600`
  for `authorized_keys`) and `IdentitiesOnly`.
- `channel ... open failed: administratively prohibited`: the requested
  destination is not in `PermitOpen`. It must be exactly
  `127.0.0.1:50000` or `127.0.0.1:50001`.
- `bind: Address already in use`: a local process is using the teammate's
  forwarding port. Stop it or use the repository's documented default endpoint
  after freeing the port.
- Tunnel connects but the doctor cannot read the game: load a save and start
  the kRPC server in KSP. The kRPC server is not available from the main menu.
- WSL2 can reach Windows only while mirrored networking is enabled. Recheck that
  setting before changing any KSP bind address.
- Use `ssh -v ksp-tunnel` for authentication and forwarding diagnostics; do not
  paste real host addresses into repository documents or reports. If the host
  uses the current `16222` port, verify the client `Port` setting as well.

## Windows OpenSSH fallback

If the SSH server must run on Windows instead of WSL2, use a dedicated local
account, keep it out of Administrators, and deny it access to the repository
with NTFS ACLs. Windows OpenSSH does not provide a Linux-style chroot, so the
forwarding-only restrictions and a no-shell policy matter more. The same
`Match User` forwarding restrictions apply, but verify the installed Windows
OpenSSH version supports the keywords before relying on them. Prefer the WSL2
setup when filesystem isolation is required.

## Related documents

- [Environment requirements](environment.md)
- [KSP environment interface](ksp-env.md)
- [KSP adapter tests and diagnostics](ksp-env.md#dependencies-and-tests)
