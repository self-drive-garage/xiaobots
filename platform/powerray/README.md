# PowerRay app

Drives a PowerVision PowerRay from a laptop, records every dive, and lets a policy steer. It is
one program. What it does depends on the DAG file that it loads:

| Mode | What it does |
| --- | --- |
| [`collect`](dags/collect.jsonc) (default) | A person drives. Video, telemetry and every command are recorded. |
| [`autonomous`](dags/autonomous.jsonc) | The same, plus a policy that may steer. The operator switches it on and can always take over. |
| [`simulation`](dags/simulation.jsonc) | The autonomous mode with a pretend rover and a test picture. Needs no robot. |
| [`replay`](dags/replay.jsonc) | A recorded dive goes through the same telemetry and policy nodes again. Shows what the policy would do now. |

## Run it

Install [Bazelisk](https://github.com/bazelbuild/bazelisk) and FFmpeg (`brew install bazelisk ffmpeg`).
Bazel downloads the compiler and everything else. Only macOS on Apple silicon has been tried, and it has
to be macOS 15.5 or newer.

```sh
bazel run //platform/powerray -- simulation
bazel run //platform/powerray
bazel run //platform/powerray -- autonomous --output ~/Dives
bazel run //platform/powerray -- replay --recording ~/Movies/PowerRay/2026-12-06_15-42-07.123456Z
bazel run //platform/powerray -- --help
```

Practise with `simulation` first. Enable the controls, unlock, steer, let go and lock work exactly as
with the robot, and its recordings are marked as simulated.

## Watch it in Lichtblick

[Lichtblick](https://github.com/lichtblick-suite/lichtblick) is a free viewer for robot data. It shows the
video, the measurements, the sticks and the log on one time line. Version 1.30 has been tried.

- **The layout:** drop [`powerray.json`](lichtblick/powerray.json) on Lichtblick's window. Once is enough.
- **Live, in every mode:** choose **Open connection**, **Foxglove WebSocket**, `ws://localhost:8765` and
  **Open**. Only programs on the same computer can connect, and they can only watch. The app's window says
  how many do.
- **A recorded dive:** drop its `.mcap` file on the window. A replay can make a new one, which shows what a
  changed policy would have done, or what an older recording without such a file contains:

```sh
bazel run //platform/powerray -- replay --recording ~/Movies/PowerRay/2026-12-06_15-42-07.123456Z --mcap ~/new.mcap --speed 0
```

| Topic | What it shows |
| --- | --- |
| `/camera` | The camera's own H.264 video. |
| `/log` | What happened, with a level: connections, texts from the rover, unlocks, commands, marks. |
| `/sticks/sent`, `/sticks/echoed` | The stick positions that left the laptop, and those that the rover repeated. |
| `/helm` | The motors, who may steer, and the lights. |
| `/heading`, `/policy` | The estimated heading, and what the policy proposes. Not in `collect`. |
| `/rover/imu`, `/rover/attitude`, `/rover/position`, `/rover/pressure`, `/rover/motor_0`, … | What the rover measures, as far as it sends it. |

[`dive.proto`](lichtblick/dive.proto) describes the fields. Live times can be a few hundredths of a second
off, those in a file are exact. Right after it connects, Lichtblick sometimes warns of high frequency topics.
That is a false alarm.

## How it is put together

```mermaid
flowchart LR
    camera --> cockpit
    camera --> recorder
    rover --> telemetry
    telemetry --> cockpit
    telemetry --> heading --> policy --> helm
    telemetry --> helm
    telemetry --> recorder
    cockpit --> helm
    cockpit --> recorder
    helm --> rover
    helm --> recorder
```

Each box is a component: a small class that only knows its own inputs and outputs. The DAG file names
the components, connects them, and puts each one in a lane. Every lane is a thread of its own, so a slow
disk cannot hold up a stop. The drawing leaves out two nodes that only listen: the journal, which notes every
unlock in a file of its own, and the one for Lichtblick.

- Only the **helm** sends anything to the robot. The operator's keys and the policy's proposal both end
  there, and the operator always wins.
- `autonomous` adds the heading and policy nodes to `collect`. `simulation` and `replay` exchange the
  nodes that touch the robot, and run on a virtual clock. All other nodes are the same code.
- `--print-dag` shows the complete graph of a mode, and every recording keeps a copy of it.

[`dag.hpp`](../../robotics/runtime/dag.hpp) explains the file format and
[`component.hpp`](../../robotics/runtime/component.hpp) what a component has to do.

**To add a policy**, write a component that publishes a `MotionProposal`, add it to
[`components.cpp`](components.cpp), and name it in a copy of `autonomous.jsonc`. It may read any output,
for example `camera.frame`. The [heading hold](control/heading_hold.cpp) is a complete example.

**To add a simulator**, write components with the outputs of [`SimulatedRover`](rover/simulated_rover.hpp)
and [`TestPatternCamera`](camera/test_pattern_camera.hpp), and name them in a copy of `simulation.jsonc`.

## At the water

1. Join the base station's `PRA_Station_…` Wi-Fi and start the app. Close other programs that use the
   camera. Allow access to the local network if macOS asks.
2. Check the moving picture, the IMU, the free space and the folder. **Check network** tells whether the
   internet still works, for example through an iPhone on USB. Recording needs no internet.
3. In **Dive setup…**, note the site, a dive group such as `20261218-pool-A`, and the conditions. Keep the
   group for all dives of one outing.
4. Center the handset sticks and click **Enable laptop controls**.
5. Submerge the rover and make sure that everyone is clear of the thrusters. **Unlock motors…** starts a
   recording, and **Confirm and unlock** sends the command. Wait for **Unlocked** or **Steering ready**.
6. Hold a key or a button to move. Letting go centers that stick. The rover can still coast or drift.
7. **Lock motors** ends the dive and its recording. **Check capture** then decodes everything and reports
   gaps. Do this before you leave the site, and keep the files even if the check fails.

| Keys | |
| --- | --- |
| W / S | Forward / reverse |
| A / D | Turn left / right |
| R / F | Rise / dive |
| Space or Esc | Release the controls at once |
| 1 to 7 | Mark a sync movement, pass, departure, recovery, lost edge, found edge or issue |

Releasing the controls, or switching to another window, centers the sticks but does not lock the motors.
**Stick input** sets how far a key pushes the stick and starts at 25%.

When the handset steers, **Record locally** starts a recording at any time. If the rover reports an unlock,
the recording starts by itself.

### If something does not work

- **W does nothing:** compare the **Mac sent** and **Rover echoed** rows. The first shows what left the
  laptop, the second what the board reports. A connected handset also causes echoes.
- **The unlock fails:** the `unlock-<time>.jsonl` files next to the dives note every request, every answer
  of the rover and every lost connection.
- **Steering ready instead of Unlocked:** some boards never confirm an unlock. The app then accepts two
  seconds of matching stick echoes instead, and does not claim to know the state of the motors.
- **Damaged pictures:** try `--transport tcp`. Check the delay of the picture before you drive.
- **The wrong network adapter:** name the right one, for example `--interface en0`.
- **No internet at the water:** in System Settings → Network → Set Service Order, move iPhone USB above
  Wi-Fi. The app reaches the rover through Wi-Fi either way.

### The heading hold is experimental

**Hold heading**, in the autonomous mode, turns the bow back when nobody touches a movement control. It
estimates the heading from the gyro, so it drifts slowly. It cannot correct a roll or a sideways drift, and
does not hold the depth.

It has only been tested without a robot. For the first try choose calm, open water with a fixed landmark,
no one near, and **Auto-turn max** at 15%. Keep the rover still for two seconds after it connects, because
that is when the gyro is calibrated. Any movement key takes over, and Space ends it. It switches itself off
at an error of 30°, after three seconds at its limit, or if turning does not help.

## What a recording contains

Every dive has its own folder in `~/Movies/PowerRay/`, named after its start in UTC.

| File | Contents |
| --- | --- |
| `capture.json` | The summary: mode, status, counts, notes, and the DAG that was running. |
| `forward.ts`, `forward-002.ts`, … | The camera's original H.264 video, from the first key picture on. A new file starts when the camera comes back. |
| `video-chunks.jsonl` | For each picture its bytes in the file, its camera time (`pts_90khz`) and when it arrived. |
| `telemetry.bin`, `telemetry-chunks.jsonl` | Every byte from the rover, and when it arrived. |
| `telemetry-samples.jsonl` | The decoded MAVLink messages. |
| `control-events.jsonl` | Commands, sent stick positions, motor and light requests, connections and marks, with up to 256 events from before the start. |
| `candidate-windows.jsonl` | Uninterrupted stretches of 2 + 6 seconds: what was seen, and how the rover was steered after it. |
| `<name of the folder>.mcap` | Everything for Lichtblick in one file. It has the video again, so a dive takes twice the space. |

`host_us` is always microseconds since the app started. The exposure time of a picture and the clock of the
IMU are not aligned with it. The sync movements are there to do that later.

`complete` means that everything was received and saved. `partial` means that something is missing, and
`capture.json` says what. If the power fails, the status stays `recording` and the files up to about a second
before are usable.

To check a dive later:

```sh
bazel run //platform/powerray/recording:check_capture -- ~/Movies/PowerRay/2026-12-06_15-42-07.123456Z
```

## Test

```sh
bazel test //...
bazel test --config=asan //...    # also --config=ubsan and --config=tsan
```

The tests need no robot and no screen. Those that need FFmpeg are skipped without it.

## Where the protocol comes from

PowerVision does not publish it. The message layout, the stick mapping and the meaning of the status texts
follow the community's [PRW10 ROS 2 driver](https://github.com/nomumu/prw10_ros/tree/d48fd1a558b1de35926ec20a2a5d66eb6b73749a).
The turn is on the MAVLink `y` axis as in that driver, not on `r` as in a later fork, because this rover did
not turn with `r`.
