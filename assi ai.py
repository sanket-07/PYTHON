class WumpusWorld:
    def __init__(self):
        self.agent_position = (1, 1)
        self.gold_position = (2, 3)
        self.wumpus_position = (3, 3)
        self.pits = [(3, 1), (4, 4)]

    def perceive(self):
        print("Agent senses environment")

    def move(self, direction):
        print(f"Agent moves {direction}")

world = WumpusWorld()
world.perceive()
world.move("Right")