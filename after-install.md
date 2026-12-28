# LCM-X is installed

1. Choose LCM-X as the context engine: `hermes config set context.engine lcm-x`
   (for a named profile, put `-p` and its name after `hermes`)
2. Restart Hermes.
3. Search by meaning needs one more package. Without it, LCM-X searches by words only. Ask the agent to call
   `lcm_doctor`: it gives you the command for your profile, ready to paste into a terminal.

The package is about 40 to 55 MB, and Hermes asks before it installs it. The model (67 MB) follows once, after the next
restart. Everything then runs on your computer. The model understands English only: for a history in another language,
stay with word search. More:
[Embedding setup](https://github.com/electricsheephq/lcm-x/blob/main/docs/embeddings-setup.md)
