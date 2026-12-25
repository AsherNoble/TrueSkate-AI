# Get the capture Mac back online

Run these checks by hand. Recovery stops at **verified access**. A network
outage can leave a healthy recording or menu test running. Preserve the current
booking and do not retry the job, cycle hub power, install updates or restart WDA.

## During an outage

1. From the laptop's collection worktree run
   `../../../.venv/bin/python scripts/ops/rig_recovery.py status`.
   This uses the existing Tailscale session, takes up to about 18 seconds and
   reports only selected fields. Exit 0 requires a fresh, complete SSH reply.
   The last contact time is a network observation. It cannot date a shutdown.
2. If there is no reply, check with the network operator. On a private home
   router with existing management access, check its internet connection and
   current clients. A saved DHCP lease can outlive a connection. Keep the
   router running. If a helper is already set up, run the commands below.
3. If someone is present, ask them to leave the lid open, check the charger,
   tap Shift once, report the screen and Wi-Fi, and see if the phone is still
   moving. Leave the phone, cables and hub alone. If the desktop responds,
   check home internet and the existing Tailscale connection. If a login or
   disk unlock is required, only a trusted operator should enter credentials
   locally or through a previously tested private console.
4. If the Mac is unresponsive, first rule out a display issue and an active
   job. A forced power cycle risks data loss. Get explicit operator approval
   before following [Apple's power procedure](https://support.apple.com/en-us/102623).
   Cycling a charger can simply put a laptop on battery.

| Observation | Next action |
|---|---|
| Local client unconfirmed | Check laptop internet and existing VPN session. Avoid starting another VPN client. |
| Home router and helper both unreachable | Check household internet and power with someone there. A helper on the same ISP cannot fix a WAN outage. |
| Matching home LAN reply, no Tailscale SSH | Use the pretested private LAN access path below. Check Mac networking and the existing VPN service. |
| No reply, Mac may be asleep | Request one local wake using the router's saved device or the helper. Wait a minute and rerun status. |
| LAN address conflict, ambiguous identity or unknown owner | Stop. Confirm the reservation, adapter and booking before acting. |
| SSH verified | Check boot, login, power, job state and disarm evidence below before taking any action. |

## Keep remote access independent of Wi-Fi

On December 12 the awake Mac received a Wi-Fi disconnect, failed to rejoin
99 times and reconnected after about an hour. The same link carried remote
access and phone commands. A network wake cannot repair a failed Wi-Fi join.

1. Confirm the site allows a wired connection and request an active port.
   With someone there, connect a supported Ethernet adapter to the Mac
   independently of the phone and probe hub. Preserve the current Wi-Fi
   connection. Check the [network service order](https://support.apple.com/guide/mac-help/change-order-network-services-mac-mchlp2711/mac)
   and record the previous settings before changing them.
2. In an idle maintenance window, compare `route -n get default` with
   `route -n get "$XR2_LAN_ADDRESS"` using the actual private address from
   the current booking. Confirm the internet path uses Ethernet, and confirm
   the actual phone route with a read-only foreground check under the lease.
   Do not assume the wired network and phone network can reach each other.
3. With someone present and no recording, confirm a fresh remote SSH session
   survives loss of the wireless path. Restore Wi-Fi and recheck phone access,
   the tunnel and the live owner. Revert the service order if routing fails.
   Leave the recovery path marked unverified until this test passes.
4. If only managed Wi-Fi is available, ask its operator to check the access
   point and authentication logs for the UTC window. Do not change network
   identities, forward ports or assume a local wake broadcast is allowed.

## Prepare for actual sleep

Use the router's existing private wake feature if supported and authorized.
Use the exact adapter the Mac will use on AC. Reserve its LAN address and test
from outside home Wi-Fi. Do not expose SSH, screen sharing, the router or a
broadcast port on the public internet.

- Check Battery → Options on the Mac. Review
  [sleep prevention on AC and network wake](https://support.apple.com/en-qa/guide/mac-help/mchle41a6ccd/mac)
  before changing anything. Verify the keep-awake service and both sleep
  assertions after login. These cannot prevent a crash.
- Prefer a tested wired adapter. For wireless capability check
  `system_profiler SPAirPortDataType | grep "Wake On Wireless"` while idle.
  [Apple's wake requirements](https://support.apple.com/en-sg/guide/remote-desktop/apd5535ee19/3.10/mac/13.6)
  include hardware support and local delivery. Test the exact adapter, power
  state, access point and subnet. A VPN alone cannot transmit a wake through
  its sleeping endpoint.
- Check which [Tailscale Mac variant](https://tailscale.com/docs/concepts/macos-variants)
  is installed. Only the open-source daemon supports operation before login.
  Never replace the live VPN remotely as a recovery experiment.
- For a working Mac with broken VPN access, prepare a separately approved
  [private route](https://tailscale.com/docs/features/subnet-routers) through
  another machine to the Mac's reserved address only. Restrict the route and
  [access policy](https://tailscale.com/docs/reference/syntax/grants) to the
  designated operator and existing [Remote Login](https://support.apple.com/guide/mac-help/allow-a-remote-computer-to-access-your-mac-mchlp1066/mac)
  service. Check the Mac's host key locally before using it. Keep this separate
  from the wake key. Never forward a whole home network as a shortcut.

## Optional Linux helper on the same LAN

Use a maintained, independently powered Ethernet device. Keep it off the
capture hub. A disconnected board cannot help. This procedure does not
install an agent on the Mac or start a background job.

1. With the owner's consent, set up [private access](https://tailscale.com/docs/install/linux)
   to the helper and verify it from off-site. Restrict access to the designated
   laptop and a dedicated unprivileged account. Use ordinary OpenSSH over the
   private network for this key. Its forced command relies on OpenSSH.
2. Put `scripts/ops/rig_lan.py` at `/usr/local/libexec/rig_lan.py`, root-owned
   and read-only for that account. Requires Python 3, iproute2 and ping.
   Reserve both LAN addresses. Store the following private JSON **only** in
   `/etc/trueskate/rig-lan.json` in a root-controlled directory. Owner root,
   group the helper's private group, mode 0640. Substitute verified values.

```json
{
  "interface": "<wired helper interface>",
  "helper_cidr": "<reserved helper IPv4>/<prefix length>",
  "rig_ipv4": "<reserved Mac LAN IPv4>",
  "rig_mac": "<Mac adapter address for this network>"
}
```

3. Configure the helper's separate public key with
   [OpenSSH restrictions](https://man.openbsd.org/OpenBSD-current/man8/sshd.8).
   Disable password login for this account. Keep private keys on the laptop.
   Pin the helper host key locally. The single authorized key line starts with

```text
restrict,command="/usr/bin/python3 -I /usr/local/libexec/rig_lan.py forced" ssh-ed25519 <public-key>
```

4. Define a private SSH alias `rig-helper` for this account and its dedicated
   identity. Test while the Mac is awake. The first command checks the local
   subnet and configuration. The second sends one ping to the reserved target.
   Require `reply_and_matching_neighbor` at setup and reject changed addresses.

```sh
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 rig-helper check-config
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 rig-helper lan-status
```

5. During an approved idle window, with no active booking and someone present,
   test real sleep and recovery. When a local wake is needed, run once

```sh
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 rig-helper wake
```

The helper rechecks its direct route and observed neighbor. A reply, recent
match or conflict suppresses the [wake packet](https://manpages.debian.org/trixie/wakeonlan/wakeonlan.1.en.html).
`sent_once_wake_unconfirmed` means one local broadcast was sent. Require fresh
laptop SSH and confirm the boot time was unchanged. Test the private fallback
separately. Keep the helper untrusted for releases, phone control and credentials.
To revoke access, remove the dedicated key and private grants and withdraw any
separately approved route.

## If sleep recovery cannot work

This laptop lacks [Apple Lights Out Management](https://support.apple.com/en-om/guide/deployment/dep580cf25bc/web).
A private [remote console](https://docs.pikvm.org/v4/) can provide video
and keyboard input if tested through boot on this exact Mac. Its
[PC power adapter](https://docs.pikvm.org/atx_board/) is incompatible.
A hard freeze still needs a person or separately approved physical power control.
Keep FileVault on. [Remote FileVault unlock over SSH](https://support.apple.com/en-mide/guide/security-pdf/sec8447f5049/1/web/1)
requires Apple silicon and macOS 26 or later. Do not count on it on Intel.

## Once reachable

- Compare `boot_epoch` with the last known reading or job start. Record
  `date -u` and `date` since rig logs and operator clocks may use different zones.
  During an idle window, check the affected time range in Console for Wi-Fi
  link changes, failed joins, successful authentication and DHCP binding.
  Record only the counts and times. A disconnect code alone does not explain
  the network operator's reason. Check recent
  sleep/wake events in `pmset -g log` and the timestamps of panic and
  WindowServer reports in DiagnosticReports. Keep logs private. Check AC power,
  the GUI user, the keep-awake assertions and the root tunnel independently.
- Read the live rig board, compare the physical owner and booking token and
  inspect the actual process, current job report and deadline. A missing
  marker or a disconnected laptop session never releases the booking.
- If running, reconnect to its evidence and wait. If finished, verify terminal
  result, disarm, restoration when applicable, outstanding exports and exact
  owner before using its ordinary release path. Preserve failed cases and caps.
  Return to the [deployment checks](../DEPLOYMENT.md#services) before any
  separately authorized collection. Never infer permission to resume from a wake.
