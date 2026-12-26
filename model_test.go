package roleplay

import (
	"math"
	"os"
	"testing"
)

func TestPolicy(t *testing.T) {
	data, err := os.ReadFile("validation.bin")
	if err != nil || len(data) != 8192*14 {
		t.Fatal("validation set", err)
	}
	total, correct, match := 0, 0, 0
	for len(data) > 0 {
		var ids [12]uint16
		for i := range ids {
			ids[i] = uint16(data[i])
		}
		var out [17]float32
		if !Logits(ids, out[:]) {
			t.Fatal("inference")
		}
		best := 0
		for i, v := range out {
			if math.IsNaN(float64(v)) {
				t.Fatal("nan")
			}
			if v > out[best] {
				best = i
			}
		}
		if best == int(data[12]) {
			correct++
		}
		if best == int(data[13]) {
			match++
		}
		total++
		data = data[14:]
		if testing.Short() && total == 32 {
			break
		}
	}
	t.Log("teacher", correct, "export", match, "total", total)
	if correct*100 < total*99 || match*100 < total*99 {
		t.Fail()
	}
}
func TestBounds(t *testing.T) {
	var out [1280]float32
	if Logits([12]uint16{1280}, out[:]) || Logits([12]uint16{}, nil) || !Logits([12]uint16{160}, out[:]) {
		t.Fail()
	}
}
func BenchmarkTurn(b *testing.B) {
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		Decide(Context{Intent: Ask, Bond: uint8(i % 5)})
	}
}

func TestMemoryPairs(t *testing.T) {
	m := Memory{Trust: 3, Heard: 1, Vow: 1}
	if React(m) != Confess {
		t.Fatal("trusted")
	}
	m.Vow = 2
	if React(m) != Accuse {
		t.Fatal("promise")
	}
	m.Last = Accuse
	if React(m) == Accuse {
		t.Fatal("repeat")
	}
	m.Vow = 1
	m.Last = Confess
	m.Previous = Confess
	if React(m) != Evade {
		t.Fatal("two turn memory")
	}
	m.Haunt = 2
	if React(m) != Omen {
		t.Fatal("haunting")
	}
}
func BenchmarkReaction(b *testing.B) {
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		React(Memory{Move: uint8(i % 4), Trust: 2, Last: Wit})
	}
}
