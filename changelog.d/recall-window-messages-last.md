- Changed: `lcm_recall` puts messages the model still has word for word in its context behind all other hits. They
  used to come first, because the current chat gets a boost, and could fill the page with text the model was already
  reading. The scores do not change. With search by meaning on, one place is kept for the best word hit; it now goes
  to the best one the model does not already have.
