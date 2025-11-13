# inkwell

Handwriting input for an inertial stylus.

Sessions can be recorded off the wire and replayed later, so the rest of the
pipeline can be worked on without the pen in hand.

```
inkwell --record capture.jsonl live
inkwell replay capture.jsonl
```
