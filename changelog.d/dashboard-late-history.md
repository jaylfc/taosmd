### Fixed

- Dashboard, messages view: a late answer from a channel you left no longer replaces the channel you are looking at.

### What was wrong

When you switched from one channel to another, the page asked the server for the first channel's history and did not cancel that request. If the answer arrived after you had switched, it filled the view with the old channel's messages, closed the new channel's live stream, and opened a stream for the old channel. If you left the messages view before the answer arrived, it opened a live stream that nothing closed. Also, when a message id was not a number, the stream start could send `after_id=NaN`.

### What is different now

- A history answer is used only when it belongs to the channel that is still open. A late answer or a late error from a channel you left is ignored.
- Leaving the messages view before the history answer arrives no longer opens a stray live stream.
- The stream start uses the highest message id that is a number. When no message id is a number, it starts from the time of the last message in the history instead of sending `after_id=NaN`.

### How to see it

Open the messages view, switch from one channel to another quickly (before the first channel's history has loaded), and watch that the messages and the live stream stay on the channel you chose.

### Upgrade

Update taOSmd, restart the server, and reload the dashboard page. No data or settings change, and the HTTP API is the same.

### Rollback

Install the previous version and reload the page. Nothing is stored in a new format.
