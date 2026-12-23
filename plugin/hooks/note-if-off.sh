#!/bin/sh
# Tells Claude when nothing answers on Steno Live's port (it was quit, or never started).
# Its tools, skills and instructions all come from the service, so without this Claude only
# knows that a server didn't connect. $1: the hook event this runs for.
curl -s -m 1 -o /dev/null "http://127.0.0.1:${STENO_PORT:-47821}/"
[ $? -eq 7 ] || exit 0 # 7: connection refused

cat <<EOF
{"hookSpecificOutput": {"hookEventName": "$1", "additionalContext": "Steno Live (live meeting transcription, the steno MCP server) isn't running on this computer right now; the user may have quit it. Only if they ask for it (/steno:start, /steno:stop, transcribing or listening to a meeting, or a past transcript), tell them in a line that Steno Live isn't running, and to be sure it's running on their machine: open Steno Live from the app launcher, then ask again. Don't start it yourself. Once it runs, its tools connect on the next try, or with /mcp."}}
EOF
