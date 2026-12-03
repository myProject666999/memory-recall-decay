package memory_test

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"testing"

	memory "memory-recall-decay"
)

const now int64 = 1000000

func ts(hoursAgo float64) int64 { return now - int64(hoursAgo*3600) }

func add(t *testing.T, s *memory.Store, id, text string, imp float64, kind string, hoursAgo float64) {
	t.Helper()
	m := memory.Memory{ID: id, Text: text, Importance: imp, Kind: kind, Timestamp: ts(hoursAgo)}
	if err := s.Add(m); err != nil {
		t.Fatalf("Add(%s, %q): %v", id, text, err)
	}
}

func checkResults(t *testing.T, got []memory.Result, want []memory.Result) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("got %d results, want %d: %+v", len(got), len(want), got)
	}
	for i := range want {
		w, g := want[i], got[i]
		if g.ID != w.ID || g.Text != w.Text || g.Kind != w.Kind ||
			g.Importance != w.Importance || g.Occurrences != w.Occurrences ||
			math.Abs(g.Similarity-w.Similarity) > 1e-9 || math.Abs(g.Score-w.Score) > 1e-9 {
			t.Fatalf("result %d: got %+v, want %+v", i, g, w)
		}
	}
}

func baseStore(t *testing.T) *memory.Store {
	t.Helper()
	s := memory.NewStore()
	add(t, s, "m1", "爱喝茶", 0.5, memory.Preference, 10)
	add(t, s, "m2", "爱喝茶！", 0.9, memory.Episodic, 200)
	add(t, s, "m3", "喝咖啡", 0.8, memory.Preference, 100)
	add(t, s, "m4", "养猫", 0.7, memory.Preference, 1000)
	add(t, s, "m5", "今天喝咖啡", 0.4, memory.Episodic, 2)
	add(t, s, "m6", "咖啡喝", 0.8, memory.Preference, 100)
	return s
}

func TestTeaQuery(t *testing.T) {
	s := baseStore(t)
	got := s.Recall("茶", now, 3, 0)
	checkResults(t, got, []memory.Result{
		{ID: "m2", Text: "爱喝茶！", Kind: memory.Episodic, Importance: 0.9, Occurrences: 2, Similarity: 0.8944, Score: 0.8042},
		{ID: "m3", Text: "喝咖啡", Kind: memory.Preference, Importance: 0.8, Occurrences: 1, Similarity: 0.2095, Score: 0.1522},
		{ID: "m6", Text: "咖啡喝", Kind: memory.Preference, Importance: 0.8, Occurrences: 1, Similarity: 0.2095, Score: 0.1522},
	})
}

func TestCoffeeQueryWithMinScore(t *testing.T) {
	s := baseStore(t)
	got := s.Recall("咖啡", now, 10, 0.39)
	checkResults(t, got, []memory.Result{
		{ID: "m3", Text: "喝咖啡", Kind: memory.Preference, Importance: 0.8, Occurrences: 1, Similarity: 0.9778, Score: 0.7104},
		{ID: "m6", Text: "咖啡喝", Kind: memory.Preference, Importance: 0.8, Occurrences: 1, Similarity: 0.9778, Score: 0.7104},
		{ID: "m2", Text: "爱喝茶！", Kind: memory.Episodic, Importance: 0.9, Occurrences: 2, Similarity: 0.4472, Score: 0.4021},
	})
}

func TestDrinkQuery(t *testing.T) {
	s := baseStore(t)
	got := s.Recall("喝", now, 5, 0)
	checkResults(t, got, []memory.Result{
		{ID: "m2", Text: "爱喝茶！", Kind: memory.Episodic, Importance: 0.9, Occurrences: 2, Similarity: 0.8944, Score: 0.8042},
		{ID: "m3", Text: "喝咖啡", Kind: memory.Preference, Importance: 0.8, Occurrences: 1, Similarity: 0.9080, Score: 0.6597},
		{ID: "m6", Text: "咖啡喝", Kind: memory.Preference, Importance: 0.8, Occurrences: 1, Similarity: 0.9080, Score: 0.6597},
		{ID: "m5", Text: "今天喝咖啡", Kind: memory.Episodic, Importance: 0.4, Occurrences: 1, Similarity: 0.9080, Score: 0.3563},
		{ID: "m4", Text: "养猫", Kind: memory.Preference, Importance: 0.7, Occurrences: 1, Similarity: 0.0628, Score: 0.0168},
	})
}

func TestNoTableChars(t *testing.T) {
	s := baseStore(t)
	if got := s.Recall("天气", now, 10, -100); len(got) != 0 {
		t.Fatalf("expected empty, got %+v", got)
	}
}

func TestKNotPositive(t *testing.T) {
	s := baseStore(t)
	for _, k := range []int{0, -1} {
		if got := s.Recall("茶", now, k, -100); len(got) != 0 {
			t.Fatalf("k=%d: expected empty, got %+v", k, got)
		}
	}
}

func TestWriteOrderIndependent(t *testing.T) {
	s := memory.NewStore()
	add(t, s, "m2", "爱喝茶！", 0.9, memory.Episodic, 200)
	add(t, s, "m1", "爱喝茶", 0.5, memory.Preference, 10)
	add(t, s, "m3", "喝咖啡", 0.8, memory.Preference, 100)
	add(t, s, "m4", "养猫", 0.7, memory.Preference, 1000)
	add(t, s, "m5", "今天喝咖啡", 0.4, memory.Episodic, 2)
	add(t, s, "m6", "咖啡喝", 0.8, memory.Preference, 100)

	got := s.Recall("茶", now, 3, 0)
	checkResults(t, got, []memory.Result{
		{ID: "m2", Text: "爱喝茶！", Kind: memory.Episodic, Importance: 0.9, Occurrences: 2, Similarity: 0.8944, Score: 0.8042},
		{ID: "m3", Text: "喝咖啡", Kind: memory.Preference, Importance: 0.8, Occurrences: 1, Similarity: 0.2095, Score: 0.1522},
		{ID: "m6", Text: "咖啡喝", Kind: memory.Preference, Importance: 0.8, Occurrences: 1, Similarity: 0.2095, Score: 0.1522},
	})
}

// TestRetryIsIdempotent mirrors the prompt's retry case: after m1 and m2 have
// merged, resubmitting m2 verbatim succeeds and leaves occurrences at 2.
func TestRetryIsIdempotent(t *testing.T) {
	s := baseStore(t)
	m := memory.Memory{ID: "m2", Text: "爱喝茶！", Importance: 0.9, Kind: memory.Episodic, Timestamp: ts(200)}
	if err := s.Add(m); err != nil {
		t.Fatalf("retry: %v", err)
	}
	got := s.Recall("茶", now, 3, 0)
	if len(got) != 3 {
		t.Fatalf("got %d results", len(got))
	}
	if got[0].ID != "m2" || got[0].Occurrences != 2 || got[0].Importance != 0.9 || got[0].Score != 0.8042 {
		t.Fatalf("retry changed record: %+v", got[0])
	}
}

// TestRetryOnSingleRecord checks the same rule when the resubmitted id is the
// only write in its record.
func TestRetryOnSingleRecord(t *testing.T) {
	s := memory.NewStore()
	m := memory.Memory{ID: "m2", Text: "爱喝茶！", Importance: 0.9, Kind: memory.Episodic, Timestamp: ts(10)}
	if err := s.Add(m); err != nil {
		t.Fatal(err)
	}
	if err := s.Add(m); err != nil {
		t.Fatalf("retry: %v", err)
	}
	got := s.Recall("茶", now, 3, 0)
	if len(got) != 1 || got[0].Occurrences != 1 || got[0].Importance != 0.9 {
		t.Fatalf("retry changed record: %+v", got)
	}
}

func TestThirdOldWriteBecomesAnchor(t *testing.T) {
	s := memory.NewStore()
	add(t, s, "m1", "爱喝茶", 0.5, memory.Preference, 10)
	add(t, s, "m2", "爱喝茶！", 0.9, memory.Episodic, 200)
	add(t, s, "m0", "爱喝茶", 0.2, memory.Preference, 300)

	got := s.Recall("茶", now, 3, 0)
	if len(got) != 1 {
		t.Fatalf("got %d results: %+v", len(got), got)
	}
	g := got[0]
	if g.ID != "m0" || g.Text != "爱喝茶" || g.Importance != 0.9 ||
		g.Occurrences != 3 || g.Kind != memory.Episodic || g.Score != 0.8773 {
		t.Fatalf("merged record: %+v", g)
	}
}

func TestThreeWritesKindPreference(t *testing.T) {
	s := memory.NewStore()
	add(t, s, "q1", "爱喝茶", 0.9, memory.Episodic, 100)
	add(t, s, "q2", "爱喝茶！", 0.5, memory.Preference, 10)
	add(t, s, "q3", "爱 喝 茶", 0.9, memory.Preference, 50)

	got := s.Recall("茶", now, 3, 0)
	if len(got) != 1 {
		t.Fatalf("got %d results", len(got))
	}
	g := got[0]
	if g.ID != "q1" || g.Text != "爱喝茶" || g.Importance != 0.9 ||
		g.Occurrences != 3 || g.Kind != memory.Preference || g.Score != 0.9567 {
		t.Fatalf("merged record: %+v", g)
	}

	// Verify invalid writes leave the record untouched and retries work.
	err := s.Add(memory.Memory{ID: "q9", Text: "爱喝茶", Importance: 1.5, Kind: memory.Preference, Timestamp: ts(1)})
	if !errors.Is(err, memory.ErrInvalidImportance) {
		t.Fatalf("expected ErrInvalidImportance, got %v", err)
	}
	if err := s.Add(memory.Memory{ID: "q2", Text: "爱喝茶！", Importance: 0.5, Kind: memory.Preference, Timestamp: ts(10)}); err != nil {
		t.Fatalf("retry of merged-away q2: %v", err)
	}
	err = s.Add(memory.Memory{ID: "q2", Text: "别的话", Importance: 0.5, Kind: memory.Preference, Timestamp: ts(10)})
	if !errors.Is(err, memory.ErrIDConflict) {
		t.Fatalf("expected ErrIDConflict, got %v", err)
	}
	got = s.Recall("茶", now, 3, 0)
	if len(got) != 1 || got[0].Occurrences != 3 || got[0].Importance != 0.9 {
		t.Fatalf("record changed after failed writes: %+v", got)
	}
}

func TestRoundingTieBreak(t *testing.T) {
	s := memory.NewStore()
	// n1 is 100 hours (360000s) before now; n2 is 600s later, i.e. 359400s ago.
	add(t, s, "n1", "喝茶", 0.5, memory.Preference, 100)
	if err := s.Add(memory.Memory{ID: "n2", Text: "茶喝", Importance: 0.4999, Kind: memory.Preference, Timestamp: now - 359400}); err != nil {
		t.Fatal(err)
	}

	got := s.Recall("茶", now, 2, 0.4062)
	if len(got) != 2 {
		t.Fatalf("got %d results", len(got))
	}
	if got[0].ID != "n2" || got[1].ID != "n1" {
		t.Fatalf("order: got %s then %s", got[0].ID, got[1].ID)
	}
	for _, g := range got {
		if g.Score != 0.4062 {
			t.Fatalf("%s score %v", g.ID, g.Score)
		}
	}
}

func TestLexicographicIDOrder(t *testing.T) {
	s := memory.NewStore()
	add(t, s, "m9", "喝咖啡", 0.8, memory.Preference, 100)
	add(t, s, "m10", "咖啡喝", 0.8, memory.Preference, 100)
	add(t, s, "m2", "啡咖喝", 0.8, memory.Preference, 100)

	got := s.Recall("咖啡", now, 10, 0)
	ids := []string{got[0].ID, got[1].ID, got[2].ID}
	if ids[0] != "m10" || ids[1] != "m2" || ids[2] != "m9" {
		t.Fatalf("order: %v", ids)
	}
	for _, g := range got {
		if g.Score != 0.7104 {
			t.Fatalf("%s score %v", g.ID, g.Score)
		}
	}
}

func TestPunctuationMergeAnchor(t *testing.T) {
	s := memory.NewStore()
	add(t, s, "m9", "喝咖啡", 0.8, memory.Preference, 100)
	add(t, s, "m10", "喝，咖啡", 0.8, memory.Preference, 100)
	add(t, s, "m2", "喝咖啡！", 0.8, memory.Preference, 100)

	got := s.Recall("咖啡", now, 3, 0)
	if len(got) != 1 {
		t.Fatalf("got %d results: %+v", len(got), got)
	}
	g := got[0]
	if g.ID != "m10" || g.Text != "喝，咖啡" || g.Occurrences != 3 || g.Score != 0.8525 {
		t.Fatalf("merged record: %+v", g)
	}
}

func TestScoreRoundsToZero(t *testing.T) {
	s := memory.NewStore()
	m := memory.Memory{ID: "a", Text: "养猫", Importance: 0.7, Kind: memory.Preference, Timestamp: 0}
	if err := s.Add(m); err != nil {
		t.Fatal(err)
	}
	const farFuture int64 = 30000000000
	got := s.Recall("猫", farFuture, 3, 0)
	if len(got) != 1 || got[0].Score != 0 {
		t.Fatalf("minScore 0: %+v", got)
	}
	if got := s.Recall("猫", farFuture, 3, 0.0001); len(got) != 0 {
		t.Fatalf("minScore 0.0001: %+v", got)
	}
}

func TestReinforcementCap(t *testing.T) {
	s := memory.NewStore()
	add(t, s, "m4", "养猫", 0.7, memory.Preference, 1000)

	want := []float64{0.2658, 0.2924, 0.3190, 0.3456, 0.3456}
	ids := []string{"m4", "x1", "x2", "x3", "x4"}
	imps := []float64{0.7, 0.3, 0.3, 0.3, 0.3}
	for i := range ids {
		if i > 0 {
			add(t, s, ids[i], "养猫", imps[i], memory.Preference, 1000)
		}
		got := s.Recall("猫", now, 3, 0)
		if len(got) != 1 {
			t.Fatalf("step %d: %d results", i, len(got))
		}
		if got[0].Occurrences != i+1 || got[0].Score != want[i] {
			t.Fatalf("step %d: %+v, want occurrences %d score %v", i, got[0], i+1, want[i])
		}
	}
}

func TestFutureTimestampNoDecay(t *testing.T) {
	s := memory.NewStore()
	m := memory.Memory{ID: "f", Text: "养猫", Importance: 0.7, Kind: memory.Preference, Timestamp: now + 5*3600}
	if err := s.Add(m); err != nil {
		t.Fatal(err)
	}
	got := s.Recall("猫", now, 3, 0)
	if len(got) != 1 {
		t.Fatalf("got %d", len(got))
	}
	// Similarity 0.9945, importance 0.7, decay 1 -> 0.6962.
	if want := 0.6962; got[0].Score != want {
		t.Fatalf("score %v, want %v", got[0].Score, want)
	}
}

func TestValidation(t *testing.T) {
	s := memory.NewStore()
	cases := []struct {
		m    memory.Memory
		want error
	}{
		{memory.Memory{ID: "a", Text: "茶", Importance: 1.5, Kind: memory.Preference}, memory.ErrInvalidImportance},
		{memory.Memory{ID: "b", Text: "茶", Importance: -0.1, Kind: memory.Preference}, memory.ErrInvalidImportance},
		{memory.Memory{ID: "c", Text: "茶", Importance: 0.5, Kind: "other"}, memory.ErrInvalidKind},
		{memory.Memory{ID: "d", Text: "  ，。！？、", Importance: 0.5, Kind: memory.Preference}, memory.ErrEmptyText},
		{memory.Memory{ID: "e", Text: "", Importance: 0.5, Kind: memory.Preference}, memory.ErrEmptyText},
	}
	for _, c := range cases {
		if err := s.Add(c.m); !errors.Is(err, c.want) {
			t.Fatalf("Add(%+v): got %v, want %v", c.m, err, c.want)
		}
	}
	// Boundary importances are valid.
	for i, imp := range []float64{0, 1} {
		m := memory.Memory{ID: fmt.Sprintf("ok%d", i), Text: fmt.Sprintf("茶%d", i), Importance: imp, Kind: memory.Preference, Timestamp: now}
		if err := s.Add(m); err != nil {
			t.Fatalf("importance %v: %v", imp, err)
		}
	}
	// An existing id with a different text is rejected.
	err := s.Add(memory.Memory{ID: "ok0", Text: "咖啡", Importance: 0.5, Kind: memory.Preference, Timestamp: now})
	if !errors.Is(err, memory.ErrIDConflict) {
		t.Fatalf("expected ErrIDConflict, got %v", err)
	}
}

func TestSixWriteOrders(t *testing.T) {
	writes := []memory.Memory{
		{ID: "q1", Text: "爱喝茶", Importance: 0.9, Kind: memory.Episodic, Timestamp: ts(100)},
		{ID: "q2", Text: "爱喝茶！", Importance: 0.5, Kind: memory.Preference, Timestamp: ts(10)},
		{ID: "q3", Text: "爱 喝 茶", Importance: 0.9, Kind: memory.Preference, Timestamp: ts(50)},
	}
	perms := [][3]int{{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}
	for _, p := range perms {
		s := memory.NewStore()
		for _, i := range p {
			if err := s.Add(writes[i]); err != nil {
				t.Fatalf("order %v: %v", p, err)
			}
		}
		got := s.Recall("茶", now, 3, 0)
		if len(got) != 1 {
			t.Fatalf("order %v: %d results", p, len(got))
		}
		g := got[0]
		if g.ID != "q1" || g.Text != "爱喝茶" || g.Importance != 0.9 || g.Occurrences != 3 ||
			g.Kind != memory.Preference || g.Score != 0.9567 {
			t.Fatalf("order %v: %+v", p, g)
		}
	}
}

func TestRecallDoesNotMutate(t *testing.T) {
	s := baseStore(t)
	first := s.Recall("喝", now, 5, 0)
	second := s.Recall("喝", now, 5, 0)
	checkResults(t, second, first)
}

func TestConcurrentAddAndRecall(t *testing.T) {
	s := baseStore(t)
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 200; i++ {
			_ = s.Add(memory.Memory{ID: "z1", Text: "爱喝茶", Importance: 0.3, Kind: memory.Preference, Timestamp: ts(5)})
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 200; i++ {
			for _, r := range s.Recall("茶", now, 3, 0) {
				// Every observed record must be internally consistent.
				if r.Occurrences >= 2 && r.Importance != 0.9 {
					t.Errorf("inconsistent snapshot: %+v", r)
				}
			}
		}
	}()
	wg.Wait()
}

func TestKindTiePreference(t *testing.T) {
	// Equal importance and equal timestamp, differing kinds: preference wins.
	s := memory.NewStore()
	add(t, s, "a", "爱喝茶", 0.9, memory.Episodic, 100)
	add(t, s, "b", "爱喝茶！", 0.9, memory.Preference, 100)
	got := s.Recall("茶", now, 3, 0)
	if len(got) != 1 {
		t.Fatalf("got %d", len(got))
	}
	if got[0].Kind != memory.Preference {
		t.Fatalf("kind %q, want preference", got[0].Kind)
	}
	if got[0].ID != "a" || got[0].Text != "爱喝茶" {
		t.Fatalf("anchor: %+v", got[0])
	}
}
