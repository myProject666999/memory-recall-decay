// Package memory implements an in-process memory store with merge-on-write,
// time decay and reinforcement, and a deterministic, concurrency-safe recall
// operation. It uses only the Go standard library.
package memory

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"
	"unicode"
)

// Kinds accepted by Memory.Kind.
const (
	Episodic   = "episodic"
	Preference = "preference"
)

// Decay half-lives, in hours.
const (
	episodicHalfLife   = 72.0
	preferenceHalfLife = 720.0
	secondsPerHour     = 3600.0

	maxReinforcementSteps = 3
)

// Sentinel errors returned (wrapped) by Store.Add.
var (
	ErrInvalidImportance = errors.New("memory: importance must be within [0,1]")
	ErrInvalidKind       = errors.New("memory: kind must be episodic or preference")
	ErrEmptyText         = errors.New("memory: text is empty after removing whitespace and punctuation")
	ErrIDConflict        = errors.New("memory: id was already stored with a different text")
)

// Memory is one submitted memory record.
type Memory struct {
	ID         string
	Text       string
	Importance float64
	Kind       string
	Timestamp  int64 // Unix seconds
}

// Result is one recall hit. Similarity and Score are rounded to four
// decimal places; Score is the rounded value used for filtering and sorting.
type Result struct {
	ID          string
	Text        string
	Kind        string
	Importance  float64
	Occurrences int
	Similarity  float64
	Score       float64
}

// Store is a concurrency-safe memory store. Its zero value is ready for use.
type Store struct {
	mu      sync.RWMutex
	records map[string]*record // normalized text -> merged record
	ids     map[string]string  // every id ever written -> raw text submitted under it
}

// MemoryStore is an alias for Store.
type MemoryStore = Store

// MemoryResult is an alias for Result.
type MemoryResult = Result

// NewStore returns an empty store.
func NewStore() *Store { return &Store{} }

// New returns an empty store.
func New() *Store { return &Store{} }

// NewMemoryStore returns an empty store.
func NewMemoryStore() *Store { return &Store{} }

// write is one accepted (non-retry) submission. Merged records keep every
// write, because kind, id, text and importance are all derived from the
// individual submissions rather than from the merged record.
type write struct {
	id         string
	text       string
	importance float64
	kind       string
	timestamp  int64
}

type record struct {
	writes []write
}

func (s *Store) init() {
	if s.records == nil {
		s.records = make(map[string]*record)
	}
	if s.ids == nil {
		s.ids = make(map[string]string)
	}
}

// Add stores one memory. A submission whose (ID, Text) pair has already been
// accepted is treated as a retry of that write: it succeeds and changes
// nothing, not even the occurrence count. Any other submission whose
// normalized text equals an existing record is merged into it.
func (s *Store) Add(m Memory) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.init()

	if prev, ok := s.ids[m.ID]; ok {
		if prev == m.Text {
			// Exactly the same write resubmitted: idempotent retry.
			return nil
		}
		return fmt.Errorf("%w: id %q has text %q, not %q", ErrIDConflict, m.ID, prev, m.Text)
	}

	if math.IsNaN(m.Importance) || m.Importance < 0 || m.Importance > 1 {
		return fmt.Errorf("%w: got %v", ErrInvalidImportance, m.Importance)
	}
	if m.Kind != Episodic && m.Kind != Preference {
		return fmt.Errorf("%w: got %q", ErrInvalidKind, m.Kind)
	}
	key := normalize(m.Text)
	if key == "" {
		return ErrEmptyText
	}

	w := write{
		id:         m.ID,
		text:       m.Text,
		importance: m.Importance,
		kind:       m.Kind,
		timestamp:  m.Timestamp,
	}
	rec, ok := s.records[key]
	if !ok {
		rec = &record{}
		s.records[key] = rec
	}
	rec.writes = append(rec.writes, w)
	s.ids[m.ID] = m.Text
	return nil
}

// derived is the merged view of all writes in one record.
type derived struct {
	id          string
	text        string
	importance  float64
	kind        string
	occurrences int
	lastSeen    int64
}

// view derives the merged record fields. It never mutates the record.
func (rec *record) view() derived {
	// Earliest write wins for id and text; ties break on the smaller id.
	earliest := rec.writes[0]
	for _, w := range rec.writes[1:] {
		if w.timestamp < earliest.timestamp ||
			(w.timestamp == earliest.timestamp && w.id < earliest.id) {
			earliest = w
		}
	}

	// Kind is decided from the individual writes: highest importance wins,
	// then the latest timestamp, then preference.
	kindWrite := rec.writes[0]
	for _, w := range rec.writes[1:] {
		switch {
		case w.importance > kindWrite.importance:
			kindWrite = w
		case w.importance < kindWrite.importance:
			// keep
		case w.timestamp > kindWrite.timestamp:
			kindWrite = w
		case w.timestamp == kindWrite.timestamp && w.kind == Preference && kindWrite.kind != Preference:
			kindWrite = w
		}
	}

	lastSeen := rec.writes[0].timestamp
	for _, w := range rec.writes[1:] {
		if w.timestamp > lastSeen {
			lastSeen = w.timestamp
		}
	}

	return derived{
		id:          earliest.id,
		text:        earliest.text,
		importance:  kindWrite.importance,
		kind:        kindWrite.kind,
		occurrences: len(rec.writes),
		lastSeen:    lastSeen,
	}
}

// Recall returns up to k memories matching query at time now, keeping only
// scores not below minScore and never returning zero similarity. It does not
// mutate the store or refresh timestamps.
func (s *Store) Recall(query string, now int64, k int, minScore float64) []Result {
	if k <= 0 {
		return []Result{}
	}

	s.mu.RLock()
	defer s.mu.RUnlock()
	if len(s.records) == 0 {
		return []Result{}
	}

	qv := vectorize(query)
	var qZero bool
	if qv == ([3]float64{}) {
		qZero = true
	}

	type hit struct {
		result   Result
		lastSeen int64
	}
	hits := make([]hit, 0, len(s.records))
	for _, rec := range s.records {
		d := rec.view()
		tv := vectorize(d.text)
		sim := similarity(qv, tv)
		if qZero || sim == 0 {
			continue
		}

		ageSeconds := int64(0)
		if now > d.lastSeen {
			ageSeconds = now - d.lastSeen
		}
		ageHours := float64(ageSeconds) / secondsPerHour
		halfLife := preferenceHalfLife
		if d.kind == Episodic {
			halfLife = episodicHalfLife
		}
		decay := math.Pow(0.5, ageHours/halfLife)

		steps := d.occurrences - 1
		if steps > maxReinforcementSteps {
			steps = maxReinforcementSteps
		}
		reinforcement := 1 + 0.1*float64(steps)

		score := round4(sim * d.importance * decay * reinforcement)
		if score < minScore {
			continue
		}
		hits = append(hits, hit{
			lastSeen: d.lastSeen,
			result: Result{
				ID:          d.id,
				Text:        d.text,
				Kind:        d.kind,
				Importance:  d.importance,
				Occurrences: d.occurrences,
				Similarity:  round4(sim),
				Score:       score,
			},
		})
	}

	// Sorting uses only the rounded score; ties break on the later last-seen
	// timestamp, then on the lexicographically smaller id.
	sort.SliceStable(hits, func(i, j int) bool {
		a, b := hits[i], hits[j]
		if a.result.Score != b.result.Score {
			return a.result.Score > b.result.Score
		}
		if a.lastSeen != b.lastSeen {
			return a.lastSeen > b.lastSeen
		}
		return a.result.ID < b.result.ID
	})

	if len(hits) > k {
		hits = hits[:k]
	}
	out := make([]Result, len(hits))
	for i, h := range hits {
		out[i] = h.result
	}
	return out
}

// vectorize builds the normalized three-dimensional vector for text, using
// only characters present in the fixed table. Unknown characters are ignored.
func vectorize(text string) [3]float64 {
	var sum [3]float64
	n := 0
	for _, r := range text {
		if v, ok := charVectors[r]; ok {
			sum[0] += v[0]
			sum[1] += v[1]
			sum[2] += v[2]
			n++
		}
	}
	if n == 0 {
		return [3]float64{}
	}
	norm := math.Sqrt(sum[0]*sum[0] + sum[1]*sum[1] + sum[2]*sum[2])
	if norm == 0 {
		return [3]float64{}
	}
	return [3]float64{sum[0] / norm, sum[1] / norm, sum[2] / norm}
}

// similarity is the dot product of two normalized vectors, clamped at zero.
func similarity(a, b [3]float64) float64 {
	dot := a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
	if dot < 0 {
		return 0
	}
	return dot
}

// charVectors is the fixed, self-contained embedding table.
var charVectors = map[rune][3]float64{
	'茶': {1, 0, 0},
	'咖': {0, 1, 0},
	'啡': {0, 1, 0},
	'喝': {0.6, 0.8, 0},
	'猫': {0, 0, 1},
	'养': {0.2, 0, 0.9},
}

// isPunctuation reports whether r is one of the punctuation characters removed
// during normalization: comma, period, exclamation mark, question mark and
// enumeration comma, in Chinese and English forms.
func isPunctuation(r rune) bool {
	switch r {
	case ',', '.', '!', '?', '，', '。', '！', '？', '、':
		return true
	}
	return false
}

// normalize removes whitespace and the supported punctuation and lowercases
// the rest. Two texts with equal normalization are the same memory.
func normalize(text string) string {
	var b strings.Builder
	b.Grow(len(text))
	for _, r := range text {
		if unicode.IsSpace(r) || isPunctuation(r) {
			continue
		}
		b.WriteRune(unicode.ToLower(r))
	}
	return b.String()
}

// round4 rounds to four decimal places (half away from zero, the usual
// Chinese "四舍五入").
func round4(v float64) float64 {
	return math.Round(v*10000) / 10000
}
