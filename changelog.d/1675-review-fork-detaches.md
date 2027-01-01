- Fix: Hermes can shorten its background review when the chat is long, which helps most with a small model window (#1675). After some
  turns Hermes lets a copy of the agent read the chat and update its memory and skills. LCM-X did not let Hermes shorten that copy, so once
  it was larger than the model's window the review ended with an error and nothing was learned. Now Hermes shortens the copy itself, in
  memory. LCM-X stores none of its messages, and your chat stays as it is. The long error report `background-review compressor detachment
  failed` no longer appears in the log for each review. The same holds for `/btw`. A review can still end early: Hermes limits its tokens
  over all calls, and some servers refuse a request without saying how much they take.
