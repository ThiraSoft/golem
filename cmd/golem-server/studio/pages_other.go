//go:build !linux

package studio

// dropPages has no equivalent here: the page cache keeps what it keeps.
var dropPages = func(path string) {}
