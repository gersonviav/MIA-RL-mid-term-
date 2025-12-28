import numpy as np
import random
import matplotlib.pyplot as plt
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
# 2. ENTORNO POKÉMON PARAMETRIZADO
# ============================================================

class PokemonWorld:
    def __init__(self, size=7,
                 r_step=-1,
                 r_obstacle=-5,
                 r_water=-12,
                 r_capture=20):

        self.size = size
        self.obstacles = [(2,2), (3,3), (5,1)]
        self.water = [(4,2), (4,3), (4,4)]  # Ajusta según tu mapa

        self.r_step = r_step
        self.r_obstacle = r_obstacle
        self.r_water = r_water
        self.r_capture = r_capture

        self.reset()

    def reset(self):
        self.pokeball = (0, 0)
        self.pokemon  = (6, 6)
        return (*self.pokeball, *self.pokemon)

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

    def step(self, action):
        pr, pc = self.pokeball
        er, ec = self.pokemon

        # Movimiento básico
        if action == 0: pr -= 1
        if action == 1: pr += 1
        if action == 2: pc -= 1
        if action == 3: pc += 1

        # Bordes
        pr = max(0, min(self.size - 1, pr))
        pc = max(0, min(self.size - 1, pc))

        # Agua como muro
        if (pr, pc) in self.water:
            reward = self.r_water
            pr, pc = self.pokeball  # No se mueve realmente
            self.pokeball = (pr, pc)
            self.move_pokemon()
            return (*self.pokeball, *self.pokemon), reward, False

        # Obstáculo
        if (pr, pc) in self.obstacles:
            reward = self.r_obstacle
            done = False

        # Captura
        elif (pr, pc) == (er, ec):
            reward = self.r_capture
            done = True

        else:
            reward = self.r_step
            done = False

        self.pokeball = (pr, pc)
        self.move_pokemon()

        return (*self.pokeball, *self.pokemon), reward, done


# ============================================================
# 3. ENTRENAR + GENERAR HEATMAP (CON SPRITES)
# ============================================================

def entrenar_y_graficar(gamma, r_step, r_water, titulo_extra=""):
    env = PokemonWorld(size=7,
                       r_step=r_step,
                       r_obstacle=-5,
                       r_water=r_water,
                       r_capture=20)

    Q = np.zeros((7,7,7,7,4))
    alpha = 0.1
    epsilon = 0.1
    episodes = 600

    # -------- ENTRENAMIENTO --------
    for ep in range(episodes):
        state = env.reset()
        while True:
            pr, pc, er, ec = state

            # política ε-greedy
            if random.random() < epsilon:
                action = random.randint(0,3)
            else:
                action = np.argmax(Q[pr, pc, er, ec])

            next_state, reward, done = env.step(action)
            npr, npc, ner, nec = next_state

            Q[pr, pc, er, ec, action] = \
                (1-alpha)*Q[pr, pc, er, ec, action] + \
                alpha*(reward + gamma*np.max(Q[npr, npc, ner, nec]))

            state = next_state
            if done:
                break

    # -------- CONSTRUIR VALUE GRID Y POLICY GRID --------
    policy_grid = np.zeros((env.size, env.size), dtype=int)
    value_grid  = np.zeros((env.size, env.size))

    # Estado fijo para graficar política
    fixed_er, fixed_ec = 6, 6

    for r in range(env.size):
        for c in range(env.size):
            q_vals = Q[r, c, fixed_er, fixed_ec]
            policy_grid[r,c] = np.argmax(q_vals)
            value_grid[r,c]  = np.max(q_vals)

    # -------- GRAFICA HEATMAP --------
    fig, ax = plt.subplots(figsize=(6,6))
    ax.set_title(f"Heatmap Q*, γ={gamma}, r_step={r_step}, r_water={r_water} {titulo_extra}")

    im = ax.imshow(value_grid, cmap="magma", origin="upper")
    plt.colorbar(im, ax=ax)

    arrow_dir = {0:(0,-0.4), 1:(0,0.4), 2:(-0.4,0), 3:(0.4,0)}

    # Flechas de política
    for r in range(env.size):
        for c in range(env.size):
            dx, dy = arrow_dir[policy_grid[r,c]]
            ax.arrow(c, r, dx, dy, head_width=0.18, head_length=0.18, color="white")

    # Agua
    for (rr,cc) in env.water:
        ax.add_patch(plt.Rectangle((cc,rr),1,1,color="#4FC3F7",alpha=0.8))

    # Obstáculos
    for (rr,cc) in env.obstacles:
        ax.add_patch(plt.Rectangle((cc,rr),1,1,color="black",alpha=0.9))

    # ======== SPRITES EN EL HEATMAP ========
    # Pikachu en su estado fijo de visualización
    pikachu_ab = AnnotationBbox(
        OffsetImage(pika_sprite, zoom=0.6),
        (fixed_ec, fixed_er),
        frameon=False
    )
    ax.add_artist(pikachu_ab)

    # Pokébola en la posición inicial (0,0)
    poke_ab = AnnotationBbox(
        OffsetImage(poke_sprite, zoom=0.6),
        (0, 0),
        frameon=False
    )
    ax.add_artist(poke_ab)
    # =======================================

    ax.grid(color="gray", linestyle="--")
    plt.show()


# ============================================================
# 4. MULTI-EXPERIMENTOS
# ============================================================

configs = [
    {"gamma": 0.7,  "r_step": -1,   "r_water": -12, "txt": " (corto plazo)"},
    {"gamma": 0.95, "r_step": -1,   "r_water": -12, "txt": " (valor futuro alto)"},
    {"gamma": 0.95, "r_step": -0.1, "r_water": -20, "txt": " (agua MUY peligrosa)"},
    {"gamma": 0.5,  "r_step": -2,   "r_water": -15, "txt": " (caminar caro)"},
]

# Generar todos los gráficos
for cfg in configs:
    entrenar_y_graficar(cfg["gamma"], cfg["r_step"], cfg["r_water"], cfg["txt"])
