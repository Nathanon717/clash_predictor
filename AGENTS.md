Commit without asking when work is complete and report tree cleanness to the user

When making any long running shell commands (collection, training etc) that is expected to 
take more than ~15m, give the command to the user to run themselves, include --state for 
long training runs so they can be paused/resumed

The users own player tag is #Q2J09JUCC