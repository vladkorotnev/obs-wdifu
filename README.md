# OBS-WDIFU

Where Did I Fuck Up?? for OBS.

Facilitates triggering a save of a Replay Buffer when an in-game event is detected. Uses screenshots over websocket, so the event must last at least around 1-2 seconds.

My personal use-case is monitoring a rhythm game note rank counter to record whenever I make a mistake.

## Setting Up

1. Open OBS and go to Output -> Replay Buffer. Set the replay buffer to a sensible duration for your use case and turn it on.
2. Set up your OBS scene and sources
3. See [config.example.toml](config.example.toml) on how to define triggers and timeouts
4. Launch whenever you need to monitor and auto record

In theory this can be also used to turn your OBS instance into a very crude and doubtfully reliable security system perhaps.

-----

by akasaka / Genjitsu Labs, 2025