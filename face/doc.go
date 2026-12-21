// Package face brings a THA3 character to life: it turns what the character
// is doing (speaking a line of audio, thinking, nothing) into a pose at any
// instant, frames the picture as a camera would, and reads emotions, from a
// tag a model writes or from a sentence's embedding, into faces.
//
// A Session puts it together over a Poser: a picture, lines of audio with an
// emotion each, and frames out on the clock of the audio, so that a client
// can show each frame when its speakers play the matching sound.
//
// The animation, the camera and the emotions come from an avatar project of
// the same author, translated; the THA3 networks are the tha3 package.
package face
