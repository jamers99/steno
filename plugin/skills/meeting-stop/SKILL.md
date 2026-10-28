---
name: meeting-stop
description: "This skill should be used when the user types /meeting-stop or says \"stop the meeting\", \"stop listening\", \"meeting's over\", \"we're done\", or \"end the recording\" while a live meeting is being transcribed. Stops transcription and offers a recap.\n"
metadata:
  version: "0.4.0"
---

# Stop a live meeting

1. Call `stop_meeting`. It waits for the last few seconds of speech to finish transcribing.
2. Confirm in one line that listening stopped and how long the meeting ran.
3. Offer, in one short line, to write up a recap with decisions and action items.
   If the user said what they want (`$ARGUMENTS`, e.g. "and give me action items"), do it now:
   call `read_transcript` for the whole meeting and write it — decisions, action items with
   owners where stated, and open questions. Keep it tight. Flag names or numbers that look
   misheard.
4. If they want the recap somewhere (a Notion page, an email draft, a ticket), use the
   matching connected tool.
