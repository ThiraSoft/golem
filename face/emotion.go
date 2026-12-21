package face

import (
	"context"
	"fmt"
	"math"
	"time"

	"github.com/ThiraSoft/golem/tha3"
)

// Emotion is one state the face can show.
type Emotion struct {
	Name    string
	Label   string // how a page names it; empty for neutral, which shows nothing
	Anchors []string
	// Faces are the ways the state shows, as THA3 pose parameters and their
	// intensity: one is picked per sentence, so a long happy answer does not
	// wear the same smile throughout. Eyes, gaze and head carry most of it:
	// the mouth is a few pixels wide on the template and the eyebrows are
	// often under a fringe.
	Faces []map[int]float32
	// Shake is how much the head bobs while the emotion shows, as in a
	// laugh: a still face with its mouth open reads as a frozen grin.
	Shake float32
	// Camera is the move the picture makes as the emotion comes up.
	Camera Cue
}

// part is one parameter of a face, or both sides of a paired one, which THA3
// orders left then right.
type part struct {
	p    int
	v    float32
	pair bool
}

func pair(left int, v float32) part { return part{left, v, true} }
func one(p int, v float32) part     { return part{p, v, false} }

func face(parts ...part) map[int]float32 {
	f := map[int]float32{}
	for _, x := range parts {
		f[x.p] = x.v
		if x.pair {
			f[x.p+1] = x.v
		}
	}
	return f
}

// Emotions is the set the reader chooses among. Neutral shows nothing, so a
// factual sentence leaves the face at rest.
var Emotions = []Emotion{
	{
		Name: "joy", Label: "joyful",
		Camera: Cue{Push: 0.035, Hz: 2.5, Zeta: 0.35, Hold: 3 * time.Second},
		Anchors: []string{
			"I'm so happy!",
			"That's brilliant, well done!",
			"Oh, how great, I can't wait!",
			"Hooray, it's finally happened!",
			"You made it? Congratulations!",
			"What a great day.",
			"I love that idea, let's do it!",
			"Now that's excellent news.",
			"We won, woohoo!",
			"That really makes me happy.",
		},
		Faces: []map[int]float32{
			// laughing, eyes shut in arcs
			face(pair(tha3.EyebrowHappyLeft, 1), pair(tha3.EyeHappyWinkLeft, 0.85), pair(tha3.MouthRaisedCornerLeft, 1),
				one(tha3.MouthIii, 0.3), one(tha3.MouthAaa, 0.25), one(tha3.HeadX, 0.12), one(tha3.NeckZ, 0.12)),
			// bright, eyes open
			face(pair(tha3.EyebrowRaisedLeft, 0.6), pair(tha3.EyebrowHappyLeft, 0.6), pair(tha3.EyeRaisedLowerEyelidLeft, 0.7),
				pair(tha3.MouthRaisedCornerLeft, 1), one(tha3.MouthIii, 0.5), one(tha3.MouthAaa, 0.35),
				one(tha3.HeadX, 0.12), one(tha3.NeckZ, -0.16)),
			// a smile that closes the eyes halfway, head turned
			face(pair(tha3.EyebrowHappyLeft, 1), pair(tha3.EyeRaisedLowerEyelidLeft, 1), pair(tha3.MouthRaisedCornerLeft, 1),
				one(tha3.MouthIii, 0.5), one(tha3.MouthAaa, 0.3), one(tha3.HeadX, 0.1), one(tha3.HeadY, 0.15), one(tha3.NeckZ, 0.1)),
		},
	},
	{
		Name: "laughter", Label: "laughing",
		Camera: Cue{Push: 0.045, Hz: 3, Zeta: 0.3, Hold: 3 * time.Second},
		Anchors: []string{
			"Hahaha!",
			"LOL, that's so funny.",
			"I'm dying of laughter.",
			"Hehe, stop it, you're making me laugh.",
			"Pfff, haha, that's nonsense!",
			"Oh no, I'm laughing on my own just thinking about it.",
			"I can't breathe, I'm laughing so hard.",
			"That's just ridiculous, haha!",
			"He fell in the pool fully dressed? Hahaha.",
			"Sorry, I can't stop laughing.",
		},
		Faces: []map[int]float32{
			// eyes shut, mouth wide, head thrown back
			face(pair(tha3.EyebrowHappyLeft, 1), pair(tha3.EyeHappyWinkLeft, 1), pair(tha3.MouthRaisedCornerLeft, 1),
				one(tha3.MouthAaa, 0.7), one(tha3.MouthIii, 0.3), one(tha3.HeadX, 0.25), one(tha3.NeckZ, 0.15), one(tha3.BodyZ, -0.06)),
			// doubled over a little, head on one side
			face(pair(tha3.EyebrowHappyLeft, 0.8), pair(tha3.EyebrowTroubledLeft, 0.3), pair(tha3.EyeHappyWinkLeft, 1),
				pair(tha3.MouthRaisedCornerLeft, 1), one(tha3.MouthAaa, 0.6), one(tha3.MouthIii, 0.4),
				one(tha3.HeadX, -0.12), one(tha3.HeadY, -0.15), one(tha3.NeckZ, -0.2), one(tha3.BodyY, 0.1)),
		},
		Shake: 1,
	},
	{
		Name: "amusement", Label: "amused",
		Camera: Cue{Push: 0.025, Hz: 2, Zeta: 0.4, Hold: 3 * time.Second},
		Anchors: []string{
			"Heh heh, got you there.",
			"You really believe that? Smart one.",
			"Oh, I see where you're going with this.",
			"It's a secret, you'll see.",
			"I'm only teasing you, come on.",
			"Oh sure, and I'm the Queen of England.",
			"Well well, what a coincidence.",
			"Who knows? Maybe yes, maybe no.",
			"You're incorrigible, you are.",
			"Oh, think you're clever, do you?",
		},
		Faces: []map[int]float32{
			// a knowing nod and a smirk: a wink, mixed with another mood,
			// only half closed the eye and looked like a droop
			face(one(tha3.EyebrowRaisedRight, 0.6), pair(tha3.EyebrowHappyLeft, 0.5), pair(tha3.EyeRaisedLowerEyelidLeft, 0.4),
				one(tha3.MouthSmirk, 1), pair(tha3.MouthRaisedCornerLeft, 0.5), one(tha3.HeadX, -0.2), one(tha3.NeckZ, 0.18), one(tha3.HeadY, -0.08)),
			// a lopsided smile: THA3 barely moves this mouth's corners, so the
			// eyes carry it, one narrowing a little more than the other, under
			// the other brow raised. One eye half shut and the other open
			// looked odd, and a sidelong look with half-lids read as wary.
			face(pair(tha3.EyebrowHappyLeft, 0.7), one(tha3.EyebrowRaisedRight, 0.5), pair(tha3.EyeRaisedLowerEyelidLeft, 0.5),
				one(tha3.EyeHappyWinkLeft, 0.3), one(tha3.EyeHappyWinkRight, 0.15),
				one(tha3.MouthAaa, 0.25), one(tha3.MouthIii, 0.6), one(tha3.MouthRaisedCornerLeft, 1), one(tha3.HeadY, -0.12), one(tha3.NeckZ, -0.12)),
			// the same with the brow higher and a quick glance aside
			face(one(tha3.EyebrowRaisedRight, 0.9), pair(tha3.EyebrowHappyLeft, 0.5), pair(tha3.EyeRaisedLowerEyelidLeft, 0.5),
				one(tha3.EyeHappyWinkLeft, 0.2), one(tha3.EyeHappyWinkRight, 0.1),
				one(tha3.IrisRotationY, 0.3), one(tha3.MouthAaa, 0.2), one(tha3.MouthIii, 0.6), one(tha3.MouthRaisedCornerLeft, 1), one(tha3.HeadY, -0.15), one(tha3.NeckZ, -0.1)),
			// eyes shut in arcs, pleased with herself, chin up and aside
			face(pair(tha3.EyeHappyWinkLeft, 1), pair(tha3.EyebrowHappyLeft, 0.5), pair(tha3.MouthRaisedCornerLeft, 1),
				one(tha3.MouthIii, 0.5), one(tha3.MouthAaa, 0.15),
				one(tha3.HeadX, 0.25), one(tha3.HeadY, 0.2), one(tha3.NeckZ, -0.08)),
		},
	},
	{
		Name: "tenderness", Label: "tender",
		Camera: Cue{Push: 0.04, Hz: 0.35, Zeta: 1, Hold: 6 * time.Second},
		Anchors: []string{
			"Oh, that's adorable.",
			"You mean a lot to me.",
			"Thank you, that's really kind.",
			"You're sweet.",
			"That really touches me.",
			"I'm here for you, you know.",
			"I missed you.",
			"I'm proud of you.",
			"Come here, give me a hug.",
			"Get some rest, you've earned it.",
		},
		Faces: []map[int]float32{
			// a soft smile, head on one side
			face(pair(tha3.EyebrowTroubledLeft, 0.3), pair(tha3.EyebrowHappyLeft, 0.7), pair(tha3.EyeHappyWinkLeft, 0.9),
				pair(tha3.MouthRaisedCornerLeft, 1), one(tha3.MouthIii, 0.35), one(tha3.MouthAaa, 0.1), one(tha3.NeckZ, 0.25)),
			face(pair(tha3.EyebrowHappyLeft, 0.8), pair(tha3.EyeRaisedLowerEyelidLeft, 0.9), pair(tha3.MouthRaisedCornerLeft, 1),
				one(tha3.MouthIii, 0.3), one(tha3.MouthAaa, 0.15), one(tha3.HeadX, -0.06), one(tha3.NeckZ, -0.22)),
		},
	},
	{
		Name: "sadness", Label: "sad",
		Camera: Cue{Push: 0.05, Hz: 0.25, Zeta: 1, Hold: 8 * time.Second},
		Anchors: []string{
			"I'm sad.",
			"That makes me sad.",
			"It's a real shame, I'm disappointed.",
			"I feel lonely.",
			"Sorry, that's bad news.",
			"Oh no, I'm so sorry for you.",
			"I miss him so much.",
			"It's over, there's nothing left to do.",
			"I really believed in it, and then no.",
			"My deepest condolences.",
			"It breaks my heart.",
		},
		Faces: []map[int]float32{
			// eyes down
			face(pair(tha3.EyebrowTroubledLeft, 1), pair(tha3.EyeRelaxedLeft, 0.45), pair(tha3.MouthLoweredCornerLeft, 1),
				one(tha3.IrisRotationX, -0.5), one(tha3.HeadX, -0.25), one(tha3.NeckZ, -0.08)),
			// looking away
			face(pair(tha3.EyebrowTroubledLeft, 0.9), pair(tha3.EyeRelaxedLeft, 0.3), pair(tha3.MouthLoweredCornerLeft, 1),
				one(tha3.MouthUuu, 0.15), one(tha3.IrisRotationY, -0.5), one(tha3.IrisRotationX, -0.3),
				one(tha3.HeadY, -0.2), one(tha3.HeadX, -0.15)),
		},
	},
	{
		Name: "worry", Label: "worried",
		Camera: Cue{Push: 0.035, Hz: 0.5, Zeta: 1, Hold: 5 * time.Second},
		Anchors: []string{
			"I'm a little scared.",
			"Are you sure it's going to be okay?",
			"That really worries me.",
			"Oh no, I hope nothing happened.",
			"Please take care of yourself.",
			"You look tired, are you sleeping enough?",
			"What if something happened to him?",
			"Let me know when you get there.",
			"I've got a bad feeling about this.",
			"You're sick? Will you be okay?",
		},
		Faces: []map[int]float32{
			// wide eyes, shrinking back
			face(pair(tha3.EyebrowTroubledLeft, 1), pair(tha3.EyeSurprisedLeft, 0.75), pair(tha3.IrisSmallLeft, 0.45),
				pair(tha3.MouthLoweredCornerLeft, 0.8), one(tha3.MouthUuu, 0.3), one(tha3.MouthAaa, 0.1),
				one(tha3.HeadX, -0.12), one(tha3.BodyZ, -0.1)),
			// an anxious glance aside
			face(pair(tha3.EyebrowTroubledLeft, 1), pair(tha3.EyeRaisedLowerEyelidLeft, 0.5), pair(tha3.IrisSmallLeft, 0.25),
				one(tha3.IrisRotationY, 0.55), one(tha3.IrisRotationX, -0.2), pair(tha3.MouthLoweredCornerLeft, 0.8),
				one(tha3.MouthDelta, 0.3), one(tha3.HeadY, 0.15), one(tha3.HeadX, -0.15)),
		},
	},
	{
		Name: "anger", Label: "annoyed",
		Camera: Cue{Push: 0.05, Hz: 2.5, Zeta: 0.8, Hold: 4 * time.Second, Shake: 0.01},
		Anchors: []string{
			"I'm furious.",
			"That really gets on my nerves.",
			"This is unacceptable!",
			"Stop it, you're annoying me.",
			"I can't stand this.",
			"Again? This can't be happening!",
			"They really take us for fools.",
			"That's the third time I've said it!",
			"It's outrageous, we pay for this?",
			"Who does he think he is?",
			"I'm sick of these delays.",
		},
		Faces: []map[int]float32{
			// a glare from under the brow
			face(pair(tha3.EyebrowAngryLeft, 1), pair(tha3.EyeUnimpressedLeft, 0.6), pair(tha3.EyeRaisedLowerEyelidLeft, 0.5),
				pair(tha3.MouthLoweredCornerLeft, 0.8), one(tha3.MouthDelta, 0.3), one(tha3.HeadX, -0.18)),
			// fed up, turning away
			face(pair(tha3.EyebrowSeriousLeft, 1), pair(tha3.EyeUnimpressedLeft, 0.85), one(tha3.IrisRotationY, -0.4),
				pair(tha3.MouthLoweredCornerLeft, 0.6), one(tha3.MouthSmirk, 0.4), one(tha3.HeadY, 0.2), one(tha3.HeadX, 0.1)),
		},
	},
	{
		Name: "surprise", Label: "surprised",
		Camera: Cue{Push: 0.06, Hz: 4, Zeta: 0.7, Hold: 2 * time.Second},
		Anchors: []string{
			"What? Really?",
			"I didn't expect that at all!",
			"Oh! That's incredible.",
			"Seriously? Wow.",
			"Well, what a surprise!",
			"Wait, wait, are you serious?",
			"Huh? What do you mean?",
			"No way! You're kidding?",
			"You, here? Well I never!",
			"Where did that come from?",
		},
		Faces: []map[int]float32{
			face(pair(tha3.EyebrowRaisedLeft, 1), pair(tha3.EyeSurprisedLeft, 1), pair(tha3.IrisSmallLeft, 0.3),
				one(tha3.MouthOoo, 0.45), one(tha3.MouthAaa, 0.2), one(tha3.HeadX, 0.18), one(tha3.BodyZ, 0.06)),
			face(pair(tha3.EyebrowRaisedLeft, 1), pair(tha3.EyeSurprisedLeft, 0.8), one(tha3.MouthAaa, 0.45),
				pair(tha3.MouthRaisedCornerLeft, 0.5), one(tha3.HeadX, 0.12), one(tha3.NeckZ, 0.15)),
		},
	},
	{
		Name: "thought", Label: "thoughtful",
		Camera: Cue{Push: 0.02, Hz: 0.3, Zeta: 1, Hold: 5 * time.Second},
		Anchors: []string{
			"Hmm, let me think.",
			"I wonder why.",
			"That's a good question.",
			"Let's see, it's not that simple.",
			"I need to weigh this carefully.",
			"It depends on a few things.",
			"Let me weigh the pros and cons.",
			"Looking more closely, it's more nuanced.",
			"Wait, let me start again from the beginning.",
			"There's probably another explanation.",
		},
		Faces: []map[int]float32{
			// looking up to the side
			face(pair(tha3.EyebrowSeriousLeft, 0.5), one(tha3.EyebrowRaisedLeft, 0.8),
				one(tha3.IrisRotationX, 0.85), one(tha3.IrisRotationY, 0.6), one(tha3.MouthUuu, 0.3),
				one(tha3.HeadX, 0.1), one(tha3.HeadY, 0.15), one(tha3.NeckZ, 0.2)),
			face(pair(tha3.EyebrowLoweredLeft, 0.6), pair(tha3.EyeUnimpressedLeft, 0.3), one(tha3.IrisRotationY, -0.5),
				one(tha3.IrisRotationX, -0.2), one(tha3.MouthSmirk, 0.4), one(tha3.HeadX, -0.08), one(tha3.NeckZ, -0.12)),
		},
	},
	{
		Name: "serenity", Label: "serene",
		Camera: Cue{Push: -0.015, Hz: 0.2, Zeta: 1, Hold: 6 * time.Second},
		Anchors: []string{
			"I feel serene.",
			"It's all fine, take your time.",
			"I feel calm and relaxed.",
			"Breathe, there's no rush.",
			"It's peaceful here.",
			"We have nothing planned, it's perfect.",
			"Listen to the rain falling, it's soothing.",
			"Don't worry, everything will work out in the end.",
			"A cup of tea and a good book, nothing more.",
			"Let it go, it doesn't matter.",
		},
		Faces: []map[int]float32{
			face(pair(tha3.EyeHappyWinkLeft, 0.9), pair(tha3.EyebrowHappyLeft, 0.5), pair(tha3.MouthRaisedCornerLeft, 1),
				one(tha3.MouthIii, 0.2), one(tha3.IrisRotationX, 0.2), one(tha3.HeadX, 0.1), one(tha3.NeckZ, 0.14)),
		},
	},
	{
		Name: "embarrassment", Label: "embarrassed",
		Camera: Cue{Push: 0.03, Hz: 1.5, Zeta: 0.6, Hold: 3 * time.Second},
		Anchors: []string{
			"Oh, stop it, you're making me blush.",
			"Um… I don't know what to say.",
			"This is a bit awkward.",
			"Oops, did I say that out loud?",
			"Don't look at me like that…",
			"I'm suddenly all shy.",
			"I'm so ashamed, I want to hide under the table.",
			"You weren't supposed to see that!",
			"I tripped in front of everyone, I wanted to disappear.",
			"You're too kind, I don't know where to put myself.",
			"Oh no, I sent the message to the wrong person.",
			"I'm turning red just thinking about it.",
		},
		Faces: []map[int]float32{
			// eyes dropped down and aside, head ducked and turned, a small awkward smile
			face(pair(tha3.EyebrowTroubledLeft, 0.8), pair(tha3.EyeRelaxedLeft, 0.4), pair(tha3.EyeRaisedLowerEyelidLeft, 0.5),
				pair(tha3.MouthRaisedCornerLeft, 0.6), one(tha3.MouthIii, 0.25), one(tha3.IrisRotationX, -0.6), one(tha3.IrisRotationY, 0.6),
				one(tha3.HeadX, -0.2), one(tha3.HeadY, 0.25), one(tha3.NeckZ, 0.12)),
			// eyes squeezed shut on an awkward grin, head tilted down
			face(pair(tha3.EyebrowTroubledLeft, 1), pair(tha3.EyeHappyWinkLeft, 1), pair(tha3.MouthRaisedCornerLeft, 0.8),
				one(tha3.MouthIii, 0.45), one(tha3.HeadX, -0.22), one(tha3.NeckZ, -0.18)),
		},
	},
	{
		Name: "sulk", Label: "sulky",
		Camera: Cue{Push: 0.03, Hz: 0.6, Zeta: 0.9, Hold: 4 * time.Second},
		Anchors: []string{
			"Hmph. I'm not talking to you anymore.",
			"That's not fair!",
			"Fine, very well, do as you like.",
			"You didn't even notice my new haircut.",
			"I'm sulking, so there.",
			"I'm hurt, so there.",
			"Pff, you're mean to me.",
			"Hmph, I'm in a mood.",
			"You could have told me before!",
			"And what about me, do I not count?",
			"You spend more time with your friends than with me.",
			"No, nothing, forget it, I'm fine.",
		},
		Faces: []map[int]float32{
			// head turned away, a side-eye back, lips pushed out
			face(pair(tha3.EyebrowAngryLeft, 1), pair(tha3.EyeUnimpressedLeft, 0.3), one(tha3.MouthUuu, 0.35),
				one(tha3.IrisRotationY, 0.8), one(tha3.HeadY, -0.35), one(tha3.NeckZ, 0.1)),
			// chin down, glaring up from under the brows
			face(pair(tha3.EyebrowAngryLeft, 1), pair(tha3.EyeUnimpressedLeft, 0.2), one(tha3.MouthUuu, 0.4),
				one(tha3.IrisRotationX, 0.5), one(tha3.HeadX, -0.22), one(tha3.NeckZ, -0.1)),
		},
	},
	{
		Name: "pride", Label: "smug",
		Camera: Cue{Push: -0.02, Hz: 0.4, Zeta: 1, Hold: 4 * time.Second},
		Anchors: []string{
			"Obviously, nobody does it better than me.",
			"I know, I'm brilliant.",
			"I told you so, see?",
			"Too easy for me.",
			"Admire the work.",
			"Who else could have done it? Nobody.",
			"You can thank me, you know.",
			"I'm the best, that's all.",
			"Without me, you'd be lost.",
			"It works thanks to me.",
			"I sorted it all out in two minutes, naturally.",
			"Admit it, I'm amazing.",
			"Lucky I'm here, huh.",
			"I'm gifted, I know.",
		},
		Faces: []map[int]float32{
			// smug to herself: eyes shut, one brow up, a smirk on one side,
			// chin down. Shut eyes in arcs with a smile read as amused
			// instead, and the chin up less smug than this.
			face(pair(tha3.EyeRelaxedLeft, 1), one(tha3.EyebrowRaisedRight, 0.8), pair(tha3.EyeRaisedLowerEyelidLeft, 0.2),
				one(tha3.MouthSmirk, 1), one(tha3.MouthRaisedCornerRight, 1),
				one(tha3.HeadX, -0.25), one(tha3.NeckZ, 0.12)),
			// looking down her nose: bored lids, one brow up, the same smirk
			face(pair(tha3.EyeUnimpressedLeft, 0.6), one(tha3.EyebrowRaisedRight, 0.8),
				one(tha3.MouthSmirk, 1), one(tha3.MouthRaisedCornerRight, 1), one(tha3.IrisRotationX, -0.35),
				one(tha3.HeadX, 0.25), one(tha3.NeckZ, 0.12)),
		},
	},
	{
		Name: "disgust", Label: "disgusted",
		Camera: Cue{Push: -0.02, Hz: 2, Zeta: 0.8, Hold: 3 * time.Second},
		Anchors: []string{
			"Yuck, that's revolting.",
			"It smells horrible.",
			"How awful, get that out of here.",
			"That's disgusting.",
			"It makes me feel sick.",
			"There are cockroaches all over the kitchen.",
			"The fridge is full of mouldy stuff.",
			"He left his dirty socks on the table.",
			"Ugh, it's slimy.",
			"I wouldn't touch that, even with gloves on.",
			"He was picking his nose while eating.",
			"The meat smelled rotten.",
		},
		Faces: []map[int]float32{
			// eyes narrowed on it askance, a grimace, pulling back and away
			face(pair(tha3.EyebrowAngryLeft, 0.8), pair(tha3.EyeUnimpressedLeft, 0.5), one(tha3.MouthEee, 0.4),
				one(tha3.MouthDelta, 0.2), pair(tha3.MouthLoweredCornerLeft, 1), one(tha3.IrisRotationY, 0.4),
				one(tha3.HeadX, 0.15), one(tha3.HeadY, -0.25), one(tha3.BodyZ, -0.1)),
			// recoiling, eyes squeezed from below, mouth open in a grimace
			face(pair(tha3.EyebrowTroubledLeft, 0.6), pair(tha3.EyebrowAngryLeft, 0.6), pair(tha3.EyeRaisedLowerEyelidLeft, 0.8),
				pair(tha3.EyeUnimpressedLeft, 0.3), one(tha3.MouthDelta, 0.45), one(tha3.MouthEee, 0.2),
				one(tha3.HeadX, 0.2), one(tha3.NeckZ, -0.15), one(tha3.BodyZ, -0.12)),
		},
	},
	{
		Name: "perplexity", Label: "puzzled",
		Camera: Cue{Push: 0.025, Hz: 1, Zeta: 0.6, Hold: 3 * time.Second},
		Anchors: []string{
			"Wait, I don't understand.",
			"What do you mean? That makes no sense.",
			"Um… are you sure about that?",
			"That's weird.",
			"I'm lost here.",
			"It doesn't add up, something's off.",
			"But why did he do that?",
			"I don't see the connection.",
			"Why is there a goat in the lift?",
			"So if I understand correctly, you repainted the car with toothpaste?",
			"I'm rereading your sentence and I still don't get it.",
			"Who had the idea of putting ketchup in the coffee?",
		},
		Faces: []map[int]float32{
			// one eye wide, the other narrowed, head tilted hard
			face(one(tha3.EyeSurprisedLeft, 1), one(tha3.EyebrowRaisedLeft, 1), one(tha3.EyeRaisedLowerEyelidRight, 1),
				one(tha3.EyeUnimpressedRight, 0.5), one(tha3.EyebrowLoweredRight, 0.8), one(tha3.MouthDelta, 0.2),
				one(tha3.NeckZ, 0.55), one(tha3.HeadY, 0.12)),
			// "huh?": eyes open, mouth rounded, looking up aside, head tilted the other way
			face(pair(tha3.EyeSurprisedLeft, 0.35), pair(tha3.EyebrowTroubledLeft, 0.5), one(tha3.MouthUuu, 0.3),
				one(tha3.IrisRotationX, 0.5), one(tha3.IrisRotationY, -0.5), one(tha3.NeckZ, -0.25), one(tha3.HeadX, 0.05)),
		},
	},
	{
		Name: "boredom", Label: "bored",
		Camera: Cue{Push: -0.02, Hz: 0.15, Zeta: 1, Hold: 8 * time.Second},
		Anchors: []string{
			"Right… and so?",
			"This is taking forever.",
			"I'm bored to death.",
			"This story again?",
			"Yes, yes, you've already told me.",
			"Meh, I'm not really interested.",
			"What an endless day.",
			"Meh.",
			"Wake me up when it's over.",
			"We've been queuing for two hours.",
			"There's nothing to do in this village.",
			"He told us about his holiday all through dinner.",
		},
		Faces: []map[int]float32{
			// heavy lids, looking off, head resting to one side
			face(pair(tha3.EyeUnimpressedLeft, 1), pair(tha3.MouthLoweredCornerLeft, 0.5), one(tha3.IrisRotationY, 0.6),
				one(tha3.HeadX, -0.08), one(tha3.NeckZ, 0.22)),
			// eyes rolled up
			face(pair(tha3.EyeUnimpressedLeft, 0.5), pair(tha3.MouthLoweredCornerLeft, 0.6), one(tha3.MouthUuu, 0.12),
				one(tha3.IrisRotationX, 1), one(tha3.HeadX, 0.12), one(tha3.HeadY, -0.12)),
		},
	},
	{
		Name: "distrust", Label: "suspicious",
		Camera: Cue{Push: 0.04, Hz: 0.4, Zeta: 1, Hold: 5 * time.Second},
		Anchors: []string{
			"Hmm, I don't really believe you.",
			"What are you up to?",
			"This is all a bit fishy.",
			"You're hiding something from me.",
			"Why are you so nice all of a sudden?",
			"Hmm, smells like a scam.",
			"It's too good to be true.",
			"I'll check for myself.",
			"Something's going on here.",
			"Your story doesn't hold up.",
			"And you think I'll swallow that?",
			"I've got my eye on you.",
			"You want something in return, is that it?",
			"Hmm, why are you looking at me like that?",
		},
		Faces: []map[int]float32{
			// eyes narrowed from below, a knowing half smile, a look aside
			face(pair(tha3.EyeRaisedLowerEyelidLeft, 0.8), pair(tha3.EyebrowHappyLeft, 0.6), pair(tha3.MouthRaisedCornerLeft, 1),
				one(tha3.MouthIii, 0.2), one(tha3.IrisRotationY, 0.4), one(tha3.NeckZ, -0.15), one(tha3.HeadX, 0.05)),
			// narrowed and heavy, leaning back, eyeing from the side
			face(pair(tha3.EyeRaisedLowerEyelidLeft, 0.8), pair(tha3.EyeUnimpressedLeft, 0.3), pair(tha3.EyebrowAngryLeft, 0.3),
				one(tha3.IrisRotationY, -0.5), one(tha3.HeadY, 0.2), one(tha3.HeadX, -0.06), one(tha3.BodyZ, -0.06)),
		},
	},
	{
		Name: "neutral", Label: "",
		Anchors: []string{
			"Here is the information you asked for.",
			"The meeting is at three o'clock.",
			"There are three files in the folder.",
			"The train leaves from the central station.",
			"I can explain how it works.",
			"The recipe calls for two hundred grams of flour.",
			"Just open the settings.",
			"The museum is open Tuesday to Sunday.",
			"It costs twelve euros.",
			"The first step is to install the software.",
		},
	},
}

// prefix is nomic's query prefix, put on both the anchors and the sentences:
// measured with it, eight test sentences out of eight fell on the expected
// emotion, against seven without.
const prefix = "search_query: "

// temperature sharpens the likenesses into weights. The emotions sit a few
// hundredths of cosine apart, so the softmax needs one this low to make a
// clear sentence clearly one thing, while an unclear one stays mixed.
const temperature = 0.03

// Embedder is what the reader measures sentences with.
type Embedder func(ctx context.Context, texts []string) ([][]float32, error)

// Reader holds the centroid of each emotion's anchors.
type Reader struct {
	embed     Embedder
	centroids [][]float32
}

// NewReader embeds the anchors once.
func NewReader(ctx context.Context, embed Embedder) (*Reader, error) {
	r := &Reader{embed: embed}
	for _, e := range Emotions {
		texts := make([]string, len(e.Anchors))
		for i, a := range e.Anchors {
			texts[i] = prefix + a
		}
		vectors, err := embed(ctx, texts)
		if err != nil {
			return nil, err
		}
		var centroid []float32
		for _, v := range vectors {
			v = unit(v)
			if centroid == nil {
				centroid = make([]float32, len(v))
			}
			if len(v) != len(centroid) {
				return nil, fmt.Errorf("emotion: embeddings of %d and %d dimensions", len(v), len(centroid))
			}
			for i, x := range v {
				centroid[i] += x
			}
		}
		r.centroids = append(r.centroids, unit(centroid))
	}
	return r, nil
}

// Mood is a weight per emotion, in the order of Emotions, summing to one.
type Mood []float32

// Read is the mood of one sentence.
func (r *Reader) Read(ctx context.Context, sentence string) (Mood, error) {
	vectors, err := r.embed(ctx, []string{prefix + sentence})
	if err != nil {
		return nil, err
	}
	return r.mood(unit(vectors[0])), nil
}

func (r *Reader) mood(v []float32) Mood {
	scores := make([]float64, len(r.centroids))
	top := math.Inf(-1)
	for i, c := range r.centroids {
		var dot float64
		for j := range c {
			dot += float64(c[j]) * float64(v[j])
		}
		scores[i] = dot / temperature
		top = max(top, scores[i])
	}
	var sum float64
	for i, s := range scores {
		scores[i] = math.Exp(s - top)
		sum += scores[i]
	}
	m := make(Mood, len(scores))
	for i, s := range scores {
		m[i] = float32(s / sum)
	}
	return m
}

// The face shows one emotion at a time, at full strength: blended, two
// faces add up to neither, and one shown at half strength misreads (eyes
// shut in a smile become a suspicious squint). The mood stays a mix; it only
// chooses.

// Dominant is the emotion that holds the most weight.
func (m Mood) Dominant() int {
	top := 0
	for i, w := range m {
		if w > m[top] {
			top = i
		}
	}
	return top
}

// Face is the pose the mood shows: its dominant emotion's.
func (m Mood) Face(variant int) [tha3.NumParams]float32 { return Face(m.Dominant(), variant) }

// Shake is how much the head bobs under the mood: its dominant emotion's.
func (m Mood) Shake() float32 { return Emotions[m.Dominant()].Shake }

// Label is how the page names what the face shows: its dominant emotion,
// neutral showing nothing.
func (m Mood) Label() string { return Emotions[m.Dominant()].Label }

// Face is emotion i's pose, at full strength. variant picks among its faces,
// any number doing.
func Face(i, variant int) [tha3.NumParams]float32 {
	var pose [tha3.NumParams]float32
	faces := Emotions[i].Faces
	if len(faces) == 0 {
		return pose
	}
	for p, v := range faces[(variant%len(faces)+len(faces))%len(faces)] {
		pose[p] = v
	}
	return pose
}

func unit(v []float32) []float32 {
	var n float64
	for _, x := range v {
		n += float64(x) * float64(x)
	}
	n = math.Sqrt(n)
	out := make([]float32, len(v))
	if n == 0 {
		return out
	}
	for i, x := range v {
		out[i] = float32(float64(x) / n)
	}
	return out
}
