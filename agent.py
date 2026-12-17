"""
Deep Q-Network (DQN) agent, written with NumPy only.

The network looks at the game state (19 numbers) and guesses a Q-value for
each action: "how much total reward will I get if I move this way now and
play well after that?" The agent picks the action with the highest Q-value.

It learns from its own experience:
  1. Play, and store every (state, action, reward, next_state) in a replay buffer.
  2. Take a random batch of old experiences and nudge the network so that
         Q(state, action)  gets closer to  reward + gamma * best Q(next_state)
     (the Bellman equation).
  3. Repeat thousands of times.

One network, shared by all four directions: it gets one direction's
5 numbers plus the 3 level numbers and returns that direction's Q-value.
So whatever it learns about "left" it automatically knows about "right",
"up" and "down" too, which makes learning much faster and more consistent.

Extras used here, all standard for DQN:
  - Target network: a frozen copy used for the "best Q(next_state)" part, synced
    every so often, so the network isn't chasing its own moving target.
  - Double DQN: the main network picks the next action, the target network scores it.
  - Action masking: the agent never picks a move into a wall.
  - Huber loss + Adam optimizer.
"""
import numpy as np


class QNetwork:
    """A small fully connected network: input -> hidden -> hidden -> one Q-value per action."""

    def __init__(self, sizes, lr, rng):
        self.lr = lr
        self.W, self.b = [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            self.W.append(rng.normal(0, np.sqrt(2 / fan_in), (fan_in, fan_out)).astype(np.float32))
            self.b.append(np.zeros(fan_out, dtype=np.float32))
        # Adam optimizer state
        self.t = 0
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]

    def predict(self, x):
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.maximum(x, 0)  # ReLU
        return x

    def train_step(self, x, actions, targets):
        """One gradient step pushing Q(x, action) toward target. Returns the loss."""
        # Forward pass, keeping each layer's output for backprop
        layers = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            out = layers[-1] @ W + b
            if i < len(self.W) - 1:
                out = np.maximum(out, 0)
            layers.append(out)
        q = layers[-1]

        # Huber loss, only on the action that was actually taken
        rows = np.arange(len(actions))
        error = q[rows, actions] - targets
        loss = np.mean(np.where(np.abs(error) < 1, 0.5 * error ** 2, np.abs(error) - 0.5))
        grad = np.zeros_like(q)
        grad[rows, actions] = np.clip(error, -1, 1) / len(actions)

        # Backward pass
        grads_W, grads_b = [], []
        for i in reversed(range(len(self.W))):
            grads_W.insert(0, layers[i].T @ grad)
            grads_b.insert(0, grad.sum(axis=0))
            if i > 0:
                grad = (grad @ self.W[i].T) * (layers[i] > 0)  # ReLU gradient

        self._adam(grads_W + grads_b)
        return float(loss)

    def _adam(self, grads, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        params = self.W + self.b
        for i, (p, g) in enumerate(zip(params, grads)):
            g = np.clip(g, -10, 10)
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * g * g
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def copy_from(self, other):
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]


class ReplayBuffer:
    """Remembers the last `size` experiences and hands out random batches."""

    def __init__(self, size, n_features, n_actions):
        self.size, self.count, self.i = size, 0, 0
        self.states = np.zeros((size, n_features), dtype=np.float32)
        self.actions = np.zeros(size, dtype=np.int64)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.next_states = np.zeros((size, n_features), dtype=np.float32)
        self.dones = np.zeros(size, dtype=np.float32)
        self.next_valid = np.zeros((size, n_actions), dtype=bool)

    def add(self, state, action, reward, next_state, done, next_valid):
        i = self.i
        self.states[i], self.actions[i], self.rewards[i] = state, action, reward
        self.next_states[i], self.dones[i], self.next_valid[i] = next_state, done, next_valid
        self.i = (i + 1) % self.size
        self.count = min(self.count + 1, self.size)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.count, batch_size)
        return (self.states[idx], self.actions[idx], self.rewards[idx],
                self.next_states[idx], self.dones[idx], self.next_valid[idx])


class DQNAgent:
    def __init__(self, per_action, n_global, n_actions=4, hidden=64, lr=5e-4, gamma=0.95,
                 buffer_size=100_000, batch_size=64, target_sync=1000, seed=0):
        # State layout: [action 0's numbers, action 1's numbers, ..., global numbers]
        self.per_action, self.n_global, self.n_actions = per_action, n_global, n_actions
        self.n_features = per_action * n_actions + n_global
        self.hidden = hidden
        self.gamma, self.batch_size, self.target_sync = gamma, batch_size, target_sync
        self.rng = np.random.default_rng(seed)
        sizes = [per_action + n_global, hidden, hidden, 1]  # one direction in, one Q-value out
        self.online = QNetwork(sizes, lr, self.rng)   # the one that learns
        self.target = QNetwork(sizes, lr, self.rng)   # frozen copy for targets
        self.target.copy_from(self.online)
        self.buffer = ReplayBuffer(buffer_size, self.n_features, n_actions)
        self.learn_steps = 0

    def _split(self, states):
        """(batch, n_features) -> (batch * n_actions, one direction's numbers + globals)"""
        b = len(states)
        dirs = states[:, :self.per_action * self.n_actions].reshape(b, self.n_actions, self.per_action)
        glob = np.repeat(states[:, None, self.per_action * self.n_actions:], self.n_actions, axis=1)
        return np.concatenate([dirs, glob], axis=2).reshape(b * self.n_actions, -1)

    def q_values(self, states, net=None):
        net = net or self.online
        return net.predict(self._split(states)).reshape(len(states), self.n_actions)

    def act(self, state, valid, epsilon=0.0):
        """Pick a move. With chance epsilon, explore with a random (legal) move."""
        if self.rng.random() < epsilon:
            return int(self.rng.choice(np.flatnonzero(valid)))
        q = self.q_values(state[None])[0]
        q[~valid] = -np.inf  # never walk into a wall
        return int(np.argmax(q))

    def remember(self, state, action, reward, next_state, done, next_valid):
        self.buffer.add(state, action, reward, next_state, done, next_valid)

    def learn(self):
        if self.buffer.count < self.batch_size:
            return None
        s, a, r, s2, done, valid2 = self.buffer.sample(self.batch_size, self.rng)

        # Double DQN target: online net chooses the next move, target net scores it
        q_next_online = self.q_values(s2)
        q_next_online[~valid2] = -np.inf
        best_next = np.argmax(q_next_online, axis=1)
        q_next_target = self.q_values(s2, self.target)[np.arange(len(a)), best_next]
        targets = r + self.gamma * (1 - done) * q_next_target

        # Train only on the direction that was actually taken
        x = self._split(s)[np.arange(len(a)) * self.n_actions + a]
        loss = self.online.train_step(x, np.zeros(len(a), dtype=np.int64), targets.astype(np.float32))

        self.learn_steps += 1
        if self.learn_steps % self.target_sync == 0:
            self.target.copy_from(self.online)
        return loss

    # ---------- Saving / loading ----------
    def save(self, path):
        arrays = {f"W{i}": w for i, w in enumerate(self.online.W)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.online.b)})
        np.savez(path, per_action=self.per_action, n_global=self.n_global,
                 n_actions=self.n_actions, hidden=self.hidden, **arrays)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        agent = cls(int(data["per_action"]), int(data["n_global"]),
                    int(data["n_actions"]), int(data["hidden"]))
        n_layers = len(agent.online.W)
        agent.online.W = [data[f"W{i}"] for i in range(n_layers)]
        agent.online.b = [data[f"b{i}"] for i in range(n_layers)]
        agent.target.copy_from(agent.online)
        return agent
