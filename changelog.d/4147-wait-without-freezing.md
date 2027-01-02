- Fix: when one chat waits to save while a search uses the same connection, other chats can keep running.
  A save can now wait for the store even with a read open on that connection.
