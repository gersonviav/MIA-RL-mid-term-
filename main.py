import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

# ============================================================
# 1. Cargar sprites
# ============================================================

def load_local(path):
    return np.array(Image.open(path))

poke_sprite = load_local("pokeball.png")
pika_sprite = load_local("pikachu.png")
tree_sprite = load_local("tree.png")

# ============================================================
# 2. ENTORNO STYLE POKEMON (con agua como muro)
# ============================================================

class PokemonWorld:
    def __init__(self, size=7):
        self.size = size

        # Obstáculos y agua
        self.obstacles = [(2,2), (3,3), (5,1)]
        self.water = [(4,2), (4,3), (4,4)]  # <<< Ajusta tus posiciones exactas
        
        self.reset()

    def reset(self):
        self.pokeball = (0, 0)
        self.pokemon  = (6, 6)
        return (*self.pokeball, *self.pokemon)

    # Pikachu no entra al agua
    def move_pokemon(self):
        dirs = [(0,1),(0,-1),(1,0),(-1,0)]
        random.shuffle(dirs)

        r, c = self.pokemon
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.size and 0 <= nc < self.size:
                if (nr, nc) not in self.water:
                    self.pokemon = (nr, nc)
                    return
        # Si no puede moverse sin tocar agua, se queda quieto

    def step(self, action):
        pr, pc = self.pokeball
        er, ec = self.pokemon

        # Movimiento según acción
        if action == 0: pr -= 1
        if action == 1: pr += 1
        if action == 2: pc -= 1
        if action == 3: pc += 1

        # Limitar bordes
        pr = max(0, min(self.size - 1, pr))
        pc = max(0, min(self.size - 1, pc))

        # ============================================
        # 🚫 AGUA COMO MURO (NO PERMITE ENTRAR)
        # ============================================
        if (pr, pc) in self.water:
            reward = -12
            done = False
            pr, pc = self.pokeball  # vuelve atrás
            self.pokeball = (pr, pc)
            self.move_pokemon()
            return (*self.pokeball, *self.pokemon), reward, done

        # Obstáculos
        if (pr, pc) in self.obstacles:
            reward = -5
            done = False

        # Captura
        elif (pr, pc) == (er, ec):
            reward = +20
            done = True

        # Movimiento normal
        else:
            reward = -1
            done = False

        self.pokeball = (pr, pc)
        self.move_pokemon()

        return (*self.pokeball, *self.pokemon), reward, done


# ============================================================
# 3. Q-LEARNING TRAINING
# ============================================================

env = PokemonWorld(size=7)
Q = np.zeros((7,7,7,7,4))

alpha = 0.1
gamma = 0.95
epsilon = 0.1
episodes = 700

reward_history = []

for ep in range(episodes):
    state = env.reset()
    total_r = 0

    while True:
        pr, pc, er, ec = state

        # epsilon-greedy
        if random.random() < epsilon:
            action = random.randint(0, 3)
        else:
            action = np.argmax(Q[pr, pc, er, ec])

        next_state, reward, done = env.step(action)
        npr, npc, ner, nec = next_state

        Q[pr, pc, er, ec, action] = \
            (1-alpha)*Q[pr, pc, er, ec, action] + alpha*(reward + gamma*np.max(Q[npr, npc, ner, nec]))

        total_r += reward
        state = next_state

        if done:
            break

    reward_history.append(total_r)


# ============================================================
# 4. ANIMACIÓN CON SPRITES
# ============================================================

fig, ax = plt.subplots(figsize=(6,6))
plt.title("Pokébola persigue a Pikachu (Q-Learning)")

def draw_frame(frame):
    ax.clear()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0,7)
    ax.set_ylim(0,7)

    env.reset()

    for _ in range(frame):
        pr, pc, er, ec = (*env.pokeball, *env.pokemon)
        action = np.argmax(Q[pr, pc, er, ec])
        env.step(action)

    # Dibujar grilla
    for x in range(8):
        ax.plot([x,x],[0,7], color="gray", linewidth=0.4)
        ax.plot([0,7],[x,x], color="gray", linewidth=0.4)

    # Obstáculos
    for (r,c) in env.obstacles:
        ab = AnnotationBbox(OffsetImage(tree_sprite, zoom=0.03), (c+0.5, 6.5-r), frameon=False)
        ax.add_artist(ab)

    # AGUA
    for (r,c) in env.water:
        ax.add_patch(plt.Rectangle((c,6-r),1,1,color="#4FC3F7",alpha=0.8))

    # Pikachu
    er, ec = env.pokemon
    ax.add_artist(AnnotationBbox(OffsetImage(pika_sprite, zoom=1.1), (ec+0.5, 6.5-er), frameon=False))

    # Pokebola
    pr, pc = env.pokeball
    ax.add_artist(AnnotationBbox(OffsetImage(poke_sprite, zoom=1.4), (pc+0.5, 6.5-pr), frameon=False))

ani = animation.FuncAnimation(fig, draw_frame, frames=40, interval=250)
plt.show()

# ============================================================
# 5. REWARD PLOT
# ============================================================

plt.figure()
plt.plot(reward_history)
plt.title("Recompensa por Episodio")
plt.grid()
plt.show()

# ============================================================
# 6. MAPA DE CALOR DEL Q + POLÍTICA
# ============================================================

policy_grid = np.zeros((env.size, env.size), dtype=int)
value_grid  = np.zeros((env.size, env.size))

fixed_er, fixed_ec = 6, 6  # estado fijo para visualizar

for r in range(env.size):
    for c in range(env.size):
        q_vals = Q[r,c,fixed_er,fixed_ec]
        policy_grid[r,c] = np.argmax(q_vals)
        value_grid[r,c]  = np.max(q_vals)

plt.figure(figsize=(8,8))
plt.title("Mapa de Calor Q* y Política (Flechas)")

im = plt.imshow(value_grid, cmap="magma", origin="upper")
plt.colorbar(im, fraction=0.046, pad=0.04)

arrow_dir = {0:(0,-0.4),1:(0,0.4),2:(-0.4,0),3:(0.4,0)}

for r in range(env.size):
    for c in range(env.size):
        dx, dy = arrow_dir[policy_grid[r,c]]
        plt.arrow(c, r, dx, dy, head_width=0.18, head_length=0.18, color="white")

# Agua
for (rr,cc) in env.water:
    plt.gca().add_patch(plt.Rectangle((cc,rr),1,1,color="#4FC3F7",alpha=0.8))

# Obstáculos
for (rr,cc) in env.obstacles:
    plt.gca().add_patch(plt.Rectangle((cc,rr),1,1,color="black",alpha=0.8))

plt.grid(color="gray", linestyle="--")
plt.show()
