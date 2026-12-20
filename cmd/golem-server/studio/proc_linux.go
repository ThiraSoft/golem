package studio

import "syscall"

// childAttr puts the child in a group of its own, so that stopping it stops
// what it started, and kills it if the parent dies without stopping it.
func childAttr() *syscall.SysProcAttr {
	return &syscall.SysProcAttr{Setpgid: true, Pdeathsig: syscall.SIGKILL}
}
