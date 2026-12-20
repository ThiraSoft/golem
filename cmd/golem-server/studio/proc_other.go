//go:build !linux

package studio

import "syscall"

// childAttr puts the child in a group of its own, so that stopping it stops
// what it started.
func childAttr() *syscall.SysProcAttr {
	return &syscall.SysProcAttr{Setpgid: true}
}
