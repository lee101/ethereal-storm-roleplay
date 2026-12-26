// Package roleplay runs the Ethereal Storm decision and next-token model offline.
package roleplay

import _ "embed"

//go:embed storm.bin
var weights []byte

type Context struct {
	Intent, Bond, Temper, Turn, Last, Chapter, Wick, Ears, Crystals, Trade, Heard, Die uint8
}

const (
	Listen = iota
	Joke
	Pry
	Ask
	Barter
	Charm
	Push
)
const (
	Rumor = iota
	Jest
	Confidence
	Refusal
	Wick
	Ears
	Firm
	Small
	Fair
	Generous
	Offended
)

// Decide chooses a legal response for this turn. No state is retained by the model.
func Decide(c Context) int {
	fields := [12]uint8{c.Intent, c.Bond, c.Temper, c.Turn, c.Last, c.Chapter, c.Wick, c.Ears, c.Crystals, c.Trade, c.Heard, c.Die}
	var tokens [12]uint16
	for i, n := range [...]uint8{7, 5, 4, 4, 12, 6, 3, 3, 4, 3, 2, 6} {
		tokens[i] = uint16(16 + 12*i + int(min(fields[i], n-1)))
	}
	var scores [11]float32
	best, end := Rumor, Firm
	if c.Intent >= Ask {
		best, end = Firm, 11
	}
	if !Logits(tokens, scores[:]) {
		return best
	}
	for i := best + 1; i < end; i++ {
		if i == Wick && c.Wick == 0 || i == Ears && c.Ears == 0 || i == Confidence && c.Heard == 0 {
			continue
		}
		if scores[i] > scores[best] {
			best = i
		}
	}
	return best
}

// Memory summarizes the last two exchanges, a commitment and the state of the investigation.
// Move is 0 listen, 1 joke, 2 press, 3 offer. Vow is 0 absent, 1 kept, 2 broken.
type Memory struct {
	Move, Trust, Voice, Stage, Last, Previous, Vow, Exposed, Proof, Haunt, Heard, Die uint8
}

const (
	Confess uint8 = 1 + iota
	Evade
	Wit
	Accuse
	Terms
	Omen
)

// React ranks dramatic beats. Zero in either history slot means no previous beat.
func React(m Memory) uint8 {
	history := func(b uint8) uint8 {
		if b < 1 || b > Omen {
			return 6
		}
		return b - 1
	}
	fields := [12]uint8{7 + min(m.Move, 3), m.Trust, m.Voice, m.Stage, history(m.Last), history(m.Previous), m.Vow, m.Exposed, m.Proof, m.Haunt, m.Heard, m.Die}
	var ids [12]uint16
	for i, n := range [...]uint8{11, 5, 4, 4, 7, 7, 3, 2, 2, 4, 2, 6} {
		ids[i] = uint16(16 + 12*i + int(min(fields[i], n-1)))
	}
	var scores [17]float32
	if !Logits(ids, scores[:]) {
		return Evade
	}
	best := 11
	for j := 12; j < 17; j++ {
		if scores[j] > scores[best] {
			best = j
		}
	}
	return uint8(best - 10)
}
