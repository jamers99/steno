---
name: stop
description: "Use when the user types /steno:stop or says \"stop the meeting\", \"stop listening\", \"meeting's over\", \"we're done\" or \"end the recording\" while Steno Live is transcribing a meeting. Stops transcription and offers a recap."
argument-hint: "[what you want afterwards, e.g. action items]"
---

# Stop a live meeting

1. Call `stop_meeting`. It waits for the last few seconds of speech to finish transcribing.
2. Confirm in one line that listening stopped and how long the meeting ran.
3. Offer, in one short line, to write up a recap with decisions and action items.
   If the user said what they want (`$ARGUMENTS`, e.g. "and give me action items"), do it now.
4. For a recap, read the whole transcript with `read_transcript`, following its "More:" hint
   until you've read every page. An improved transcript is made in the background after the
   meeting; `read_transcript` says which one it returned, and if the improved one isn't ready
   yet the live one is fine. The improved one works out who spoke from the whole meeting, so
   its speaker labels are better than the live ones, but they're still guesses.
   Write decisions, action items with owners where stated, and open questions. Give an item
   an owner only when the words make it clear ("I'll take that", said in answer to "Beth,
   can you..."), not from the speaker label alone; otherwise leave the owner open and ask.
   Keep it tight. `★` markers are moments the user flagged: make sure each is covered. Flag names or
   numbers that look misheard.
5. If speakers are still labelled S1, S2..., and the content makes clear who some are,
   offer to name them (`name_speaker`), and ask before saving anyone's voice.
6. If they want the recap somewhere (a Notion page, an email draft, a ticket), use the
   matching connected tool.
