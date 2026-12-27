"""Stateless and contextual baselines; Double DQN with replay and target network."""
from collections import deque
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .game import K


def greedy(scores):
    # Uniformly randomize true ties, rather than silently favoring action 0.
    best = np.isclose(scores, np.max(scores), rtol=0, atol=1e-8)
    return best.astype(float)/best.sum()


class Bandit:
    def __init__(self, alpha):
        self.q = np.zeros(K)
        self.alpha = alpha

    def probs(self, state):
        return greedy(self.q)

    def learn(self, state, a, r, nxt, terminal):
        self.q[a] += self.alpha*(r-self.q[a])

    def checkpoint(self):
        return {"q": self.q.tolist(), "alpha": self.alpha}


class Linear:
    """Disjoint ridge contextual bandit with LinUCB exploration in training."""
    def __init__(self, dim, bonus=.15):
        self.inv = np.repeat(np.eye(dim)[None], K, axis=0)
        self.b = np.zeros((K,dim))
        self.bonus = bonus

    def probs(self, state, explore=False):
        x = state.astype(float)
        means = np.einsum("i,kij,kj->k", x, self.inv, self.b)
        if explore:
            means += self.bonus*np.sqrt(np.maximum(0, np.einsum("i,kij,j->k", x, self.inv, x)))
        return greedy(means)

    def learn(self, state, a, r, nxt, terminal):
        x = state.astype(float)
        z = self.inv[a]@x
        self.inv[a] -= np.outer(z, z)/(1+x@z)
        self.b[a] += r*x

    def checkpoint(self):
        return {"inv": self.inv.tolist(), "b": self.b.tolist(), "bonus": self.bonus}


class QNet(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim,width), nn.ReLU(), nn.Linear(width,width), nn.ReLU())
        self.value = nn.Linear(width,1)
        self.advantage = nn.Linear(width,K)

    def forward(self, x):
        z = self.body(x)
        adv = self.advantage(z)
        return self.value(z)+adv-adv.mean(dim=-1,keepdim=True)


class DDQN:
    def __init__(self, dim, seed, cfg, gamma):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(cfg["device"])
        self.net = QNet(dim, cfg["width"]).to(self.device)
        self.target = QNet(dim, cfg["width"]).to(self.device)
        self.target.load_state_dict(self.net.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=cfg["lr"])
        self.replay = deque(maxlen=cfg["replay"])
        self.gamma = gamma
        self.batch = cfg["batch"]
        self.sync = cfg["target_sync"]
        self.learn_every = cfg["learn_every"]
        self.steps = 0

    @torch.no_grad()
    def probs(self,state):
        x = torch.as_tensor(state,device=self.device).unsqueeze(0)
        return greedy(self.net(x).squeeze(0).cpu().numpy())

    def learn(self, state, a, r, nxt, terminal):
        self.replay.append((state.copy(),a,r,nxt.copy(),terminal))
        self.steps += 1
        if len(self.replay) < self.batch or self.steps % self.learn_every:
            return
        batch = [self.replay[i] for i in self.rng.choice(len(self.replay), self.batch, replace=False)]
        s, a, r, ns, done = zip(*batch)
        def tensor(x,dtype):
            return torch.as_tensor(np.asarray(x),dtype=dtype,device=self.device)
        s, ns = tensor(s,torch.float32), tensor(ns,torch.float32)
        a = tensor(a,torch.long).unsqueeze(1)
        r, done = tensor(r,torch.float32), tensor(done,torch.float32)
        pred = self.net(s).gather(1,a).squeeze(1)
        with torch.no_grad():
            chosen = self.net(ns).argmax(1, keepdim=True)
            nxt = self.target(ns).gather(1,chosen).squeeze(1)
            y = r + self.gamma*(1-done)*nxt
        loss = F.smooth_l1_loss(pred,y)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(),5.)
        self.optimizer.step()
        if self.steps % self.sync == 0:
            self.target.load_state_dict(self.net.state_dict())

    def checkpoint(self):
        return {k:v.detach().cpu() for k,v in self.net.state_dict().items()}


LEARNERS = ("bandit","linear","neural","dqn")


def create(kind, dim, seed, cfg):
    if kind == "bandit":
        return Bandit(cfg["alpha"])
    if kind == "linear":
        return Linear(dim)
    if kind in ("neural","dqn"):
        return DDQN(dim,seed,cfg,0. if kind=="neural" else cfg["gamma"])
    raise ValueError(kind)


def training_probs(agent,state,kind,step,total,cfg):
    if kind=="linear":
        return agent.probs(state,explore=True)
    eps = cfg["epsilon_end"] + (cfg["epsilon_start"]-cfg["epsilon_end"])*max(0.,1-step/max(1,total-1))
    return (1-eps)*agent.probs(state) + eps/K
