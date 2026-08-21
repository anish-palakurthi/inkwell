# Recorded sessions

These files are **simulator captures**, not recordings from a physical pen.

They exist so replay and enrolment can be exercised against bytes that live
in the repository, the same way a hardware session would be. Each JSONL file
starts with a header whose `meta.source` is `simulate`.

| file | what it is |
|---|---|
| `hello-world.jsonl` | `inkwell simulate "hello world" --seed 17 --drop-rate 0` |
| `enrol-pangram.jsonl` | the default enrolment phrase, seed 21, no drops |

A live BLE capture would use `meta.source = live` and is not included here.
`captures/` is gitignored for those.
