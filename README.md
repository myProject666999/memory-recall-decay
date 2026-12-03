# memory-recall-decay

`memory` is a small, dependency-free Go package implementing a memory store
with merge-on-write, time decay, reinforcement and recall scoring.

```go
s := memory.NewStore()
s.Add(memory.Memory{ID: "m1", Text: "爱喝茶", Importance: 0.5, Kind: memory.Preference, Timestamp: 964000})
hits := s.Recall("茶", 1000000, 3, 0)
```

## Rules implemented

- **Write validation.** Importance must be in `[0, 1]`, kind must be
  `episodic` or `preference`, and text must not be empty after whitespace and
  punctuation removal. An id that has ever been stored with a different text
  is rejected. Submitting an identical `(ID, Text)` pair again is an idempotent
  retry — it succeeds and changes nothing, not even the occurrence count.
  Merged-away ids still count for both rules.
- **Merging.** Texts are equal when whitespace and punctuation (`,` `.` `!`
  `?` `，` `。` `！` `？` `、`) are removed and the rest is lowercased. The merged
  record keeps every individual write, so each of the fields below is derived
  from the writes, not from a previously merged value:
  - id and text: from the earliest write, ties broken by the smaller
    lexicographic id;
  - importance: the largest importance;
  - last-seen: the latest timestamp;
  - occurrences: the number of writes;
  - kind: from the write with the largest importance, ties broken by the latest
    timestamp, then by `preference`.
- **Scoring.** `similarity × importance × decay × reinforcement`, rounded
  half-away-from-zero to four decimals before filtering and sorting.
  - Similarity is the dot product of the mean of the fixed per-character
    vectors (茶 / 咖 / 啡 / 喝 / 猫 / 养), normalized, clamped at zero; characters
    outside the table are ignored.
  - Decay is `0.5^(ageHours/halfLife)` with half-lives of 72h (episodic) and
    720h (preference); a future last-seen timestamp counts as age zero.
  - Reinforcement is `1 + 0.1 × min(occurrences−1, 3)`. The cap is applied
    per recall, not baked into the stored record.
- **Recall.** `k <= 0` or a zero query vector returns nothing. Rounds are
  filtered by the raw minimum score (which may be negative), zero-similarity
  records are always dropped, and ties on the rounded score break on the later
  last-seen timestamp and then on the lexicographically smaller id. Recall
  never mutates the store or refreshes timestamps.
- **Concurrency.** A single RWMutex serializes writes; readers only ever see
  the state after a complete write.

## Tests

`go test ./...` covers every example in the task description (scores,
rounding ties, id ordering, retry/conflict behavior, reinforcement cap,
rounding to zero, future timestamps and six write orders) plus a `-race`-clean
concurrent add/recall test.
