# PowerRay app

Drives a PowerVision PowerRay from a laptop, records every dive, and lets a policy steer. It is
one program. What it does depends on the DAG file that it loads:

| Mode | What it does |
| --- | --- |
| [`collect`](dags/collect.jsonc) (default) | A person drives. Video, telemetry and every command are recorded. |
| [`autonomous`](dags/autonomous.jsonc) | The same, plus a policy that may steer. The operator switches it on and can always take over. |
| [`simulation`](dags/simulation.jsonc) | The autonomous mode with a pretend rover and a test picture. Needs no robot. |
| [`replay`](dags/replay.jsonc) | A recorded dive goes through the same telemetry and policy nodes again. Shows what the policy would do now. |

![The window during a dive in the simulation](cockpit/window.png)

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

Practice with `simulation` first. Starting a dive, steering and ending it work as with the robot, and its
recordings are marked as simulated.

## At the water

1. Join the base station's `PRA_Station_…` Wi-Fi and start the app. Close other programs that use the
   camera. Allow access to the local network if macOS asks. The app keeps the Mac awake as long as the lid is
   open.
2. Read the list **Before the dive** at the lower right. It shows what is missing, and what to do about it.
3. If you like, write down the place and the conditions in **Dive notes…**, and a group such as
   `20261218-pool-A`. Keep the group for all dives of one outing.
4. Put the rover under water. It does not start its motors in the air.
5. Click **Start dive**. When everyone is clear of the propellers, click **Yes, start the motors**. That one
   step gives you the sticks, sets the gear and unlocks the motors, and the recording starts by itself. If the
   rover refuses, the window says why.
6. Hold a key, or its button in the window, or push a stick of a [game controller](#with-a-game-controller).
   Letting go centers the rover's stick. The rover can still coast or drift.
7. **End dive** switches the motors off and ends the recording. The window then says **Complete**, or what is
   missing.
8. **Check files** reads the whole recording again. Do this before you leave the site, and keep the files even
   if the check fails.

| Keys | |
| --- | --- |
| W / S | Forward / back |
| A / D | Turn left / right |
| R / F | Rise / dive |
| Space or Esc | Stop: centers the sticks and switches the policy off. The next key moves the rover again |
| - and = | Less or more power, also while you drive |
| L | Lights |
| H | Hold heading, in the autonomous mode |
| 1 to 7 | Mark a sync movement, pass, departure, recovery, lost edge, found edge or issue |

When you steer with the keys and another window comes to the front, the app centers the sticks and says
**Paused**. The motors stay on. Click the window, let go of all keys, and drive on.

If the handset has started the motors, **Take over** gives the sticks to the laptop. **Give the sticks to the
handset** in **Details** is the way back.

Closing the window during a dive ends the dive first. If the handset has the sticks, the window asks before it
closes, and leaves the motors as they are.

### With a game controller

A PlayStation 4 controller does everything that a dive needs. [Connect it](https://support.apple.com/en-us/111100)
to the Mac once. After that its PS button brings it back, also during a dive.

![The bar at the bottom of the window while a controller steers](cockpit/controller.png)

| Controller | |
| --- | --- |
| Left stick up / down | Forward / back |
| Right stick up / down | Rise / dive |
| Either stick left / right | Turn left / right |
| Circle | Stop, like Space |
| Direction buttons up / down | More / less power |
| R1 / L1 | Higher / lower gear |
| Triangle | Lights |
| Square | Hold heading, in the autonomous mode |
| OPTIONS | **Start dive** |
| Cross, held for one second | **Yes, start the motors** |
| OPTIONS, held for one second | **End dive**, also one that the handset has started |
| OPTIONS, pressed briefly | **Take over** from the handset |

The farther you push a stick, the more the rover's stick moves, up to the chosen power. On the rover's own handset,
the right stick drives forward and back. If you are used to that, choose **Right stick** in **Details**, or set
`drive_stick` in [`collect.jsonc`](dags/collect.jsonc).

- **Either the controller steers or the keys do**, whichever you touched last. The window shows either the sticks or
  the keys. A movement key takes over at once, even while a stick is pushed or a button hangs.
- **Another window may be in front** while you drive with the controller, and also when you end the dive with it.
  **Start dive** and **Take over** need the app's window in front, and so do the keys.
- **If the controller goes away**, the app centers the rover's sticks, switches the policy off and says so. But when
  its radio link breaks, because you walked too far or its battery is empty, macOS needs time to notice. Until then
  its sticks and buttons count as they were. Bluetooth's default is
  [20 seconds](https://www.bluetooth.com/wp-content/uploads/Files/Specification/HTML/Core-54/out/en/host-controller-interface/host-controller-interface-functional-specification.html).
  Nobody has measured it here yet. So stay close to the laptop and keep the app's window in front. If the rover does
  not stop, press Space or a movement key.
- **macOS switches off a controller that nobody has touched for 15 minutes.** Charge it before a trip, because the
  app does not show its battery.
- **Press the PS button only to bring the controller back.** While it is connected, macOS may
  [open its Games app or Spotlight](https://support.apple.com/en-us/105118) with that button. You can still drive and
  end the dive then.
- **With several controllers**, the first that the app finds steers.
- Marks, notes, **Record** and **Give the sticks to the handset** stay on the laptop.

It has not steered the real rover yet. Other controllers that [GLFW](https://www.glfw.org) knows should work too, but
nobody has tried one.

### Power and gear

**Power** is how far a key moves the rover's stick, or a controller's stick that is pushed all the way. **Gear** is
the rover's own speed setting: 1, 2 or 4 knots, says page 16 of the
[manual](https://asset.conrad.com/media10/add/160267/c1/-/ml/001785519ML01/001785519ML01-ml.pdf).
Without a command the rover stays in Low, and hardly moves against a current.

The app starts with 75% and Medium. [`collect.jsonc`](dags/collect.jsonc) sets that, and the window can change both
at any time. A check mark beside **Gear** means that the rover reports the chosen one.

The command for the gear comes from the community's driver and **has not been tried on the real rover yet**. That
driver's author found High unstable and hard to steer. Try each gear in calm water first, close to the boat.

### If something does not work

- **The keys or the controller do nothing:** the state at the top left and the message over the picture say why.
- **The rover does not do what you steer:** compare **Sent** and **The rover heard** in **Details**. The first is
  what left the laptop, the second what the rover repeats. A connected handset also causes echoes.
- **The rover does not start:** the `unlock-<time>.jsonl` files next to the dives note every request, every
  answer of the rover and every lost connection.
- **The connection breaks off during a dive:** a rover that hears nothing centers its sticks by itself, but its
  motors may stay on. The app connects again on its own. Then **Take over** goes on with the dive, and **End dive**
  switches the motors off. You can choose **End dive** while the rover is silent too, but nobody knows whether that
  worked until it reports again.
- **The rover is on its side:** let go of the controls until it is upright. While it lies on its side, **Rise** and
  **Dive** push it sideways.
- **Damaged pictures:** try `--transport tcp`. Check the delay of the picture before you drive.
- **The wrong network adapter:** name the right one, for example `--interface en0`.
- **No internet at the water:** the app needs none. To have it anyway, for example through an iPhone on USB, go to
  System Settings → Network → Set Service Order, and move iPhone USB above Wi-Fi. The app reaches the rover
  through Wi-Fi either way. **Check network** tells whether both work.

### The heading hold is experimental

**Hold heading**, in the autonomous mode, turns the bow back when nobody steers. It uses the heading that the rover
works out itself. Nobody has checked yet whether its 0° is north, which does not matter here. It cannot correct a
roll or a sideways drift, and does not hold the depth.

It has never steered the real rover. For the first try choose calm, open water with a fixed landmark, no one
near, and 15% in **Details** as the most that the policy may push the sticks. Any movement key or stick takes over,
and Space or the circle ends it. It waits while the rover leans more than 45° to a side or 60° forward or back. It
gives up at an error of 30°, after three seconds at its limit, or if turning does not help.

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
| `/helm` | What the operator has chosen: who steers, the power, the gear and the lights. |
| `/heading`, `/policy` | The heading to steer by, and what the policy proposes. Not in `collect`. |
| `/rover/status`, `/rover/mode` | What the rover reports: whether its motors are unlocked, its lights and its gear. |
| `/rover/depth`, `/rover/attitude`, `/rover/imu`, `/rover/pressure` | How deep the rover is, how it lies in the water, and what its sensors measure. |
| `/rover/battery`, `/rover/motor/left`, `/rover/motor/right`, `/rover/motor/vertical` | The battery, and each motor's speed. |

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

- Only the **helm** sends anything to the robot. What the operator does and what the policy proposes both end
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

## What a recording contains

Every dive has its own folder in `~/Movies/PowerRay/`, named after its start in UTC. A recording starts when the
rover reports that its motors are on, no matter who switched them on, and ends when it reports them off. The
button **Record** starts and stops one by hand.

| File | Contents |
| --- | --- |
| `capture.json` | The summary: mode, status, counts, notes, and the DAG that was running. |
| `forward.ts`, `forward-002.ts`, … | The camera's original H.264 video, from the first key picture on. A new file starts when the camera comes back. |
| `video-chunks.jsonl` | For each picture its bytes in the file, its camera time (`pts_90khz`) and when it arrived. |
| `telemetry.bin`, `telemetry-chunks.jsonl` | Every byte from the rover, and when it arrived. |
| `telemetry-samples.jsonl` | The decoded MAVLink messages, with the depth, the battery, the gear and the state of the motors. |
| `control-events.jsonl` | Commands, sent stick positions, requests for the motors, the gear and the lights, connections and marks, with up to 256 events from before the start. |
| `candidate-windows.jsonl` | Uninterrupted stretches of 2 + 6 seconds: what was seen, and how the rover was steered after it. |
| `<name of the folder>.mcap` | Everything for Lichtblick in one file. It has the video again, so a dive takes twice the space. |

`host_us` is always microseconds since the app started. The exposure time of a picture and the clock of the
IMU are not aligned with it. The sync movements are there to do that later.

`complete` means that everything was received and saved. `partial` means that something is missing, and
`capture.json` says what. If the power fails, the status stays `recording` and the files up to about a second
before are usable.

Recordings made before version 1.1.0 call the depth `ned_velocity_m_s[2]`, and leave out the battery, the gear
and the state of the motors. The bytes in `telemetry.bin` have all of it, so a replay shows it for them too.
Since version 1.2.0 the values of `pilot_input` can be fractions, because a controller's stick moves gradually.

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

PowerVision does not publish it. The message layout, the stick mapping, the gears and the meaning of the status
texts follow the community's [PRW10 ROS 2 driver](https://github.com/nomumu/prw10_ros/tree/d48fd1a558b1de35926ec20a2a5d66eb6b73749a).
The turn is on the MAVLink `y` axis as in that driver, not on `r` as in a later fork, because this rover did
not turn with `r`.

The rest was measured on six recorded dives in the sea on 2026-12-27. The rover uses some standard messages in
its own way, and [`telemetry_decoder.cpp`](rover/telemetry_decoder.cpp) shows how:

- `PV_STATUS` says whether the motors are unlocked. The text "MANUAL CONTROL LOST" only means that the rover has
  centered its sticks: the motors stay unlocked.
- `LOCAL_POSITION_NED` has the depth where the standard has the downward speed.
- `HEARTBEAT` has the gear in `custom_mode`. It was 0 on all six dives. That 0 is Low follows from the driver.
