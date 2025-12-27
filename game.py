import sys

world = [["Safe ","Breeze","stench","Pit  ","Breeze"],
         ["Stench","Wumpus","Stench","Stench","Safe "],
         ["Safe ","Stench","Safe ","Glitter"],
         ["Safe","Safe","Safe","Safe"]]


visited = [[False for _ in range(5)] for _ in range(4)]

x,y = 0,0
has_gold = False
is_alive = True

def display_menu():
    print("")
    print("__WUMPUS WORLD MENU__")
    print("1. Move Up")
    print("2. Move Down")
    print("3. Move Left")
    print("4. Move Right")
    print("5. Sense Environment")
    print("6. Grab Gold")
    print("7. Exit Game")
    print("")
    return input ("Choose an action : ")

def print_world_view():
    print()
    print("Current World View:")
    for i in range(4):
        for j in range(4):
            if i == x and j == y:
                print("A", end=" ")
            elif visited[i][j]:
                if world[i][j] == "Glitter"and not has_gold:
                    print("G", end=" ") 
                else:
                    print(".", end=" ")
            else:
                print("*", end=" ")
        print()
        
def sense_environment():
    global is_alive
    perception = world[x][y]
    visited[x][y] = True
    print()
    print(f"Current Location: ({x}, {y})")
    if perception == "Safe  ":
        print("Perception : It is safe here.")
    elif "Breeze" in perception:
        print("Perception : It is breezy here ... A pit is nearby!")
    elif perception == "Wumpus":
        print("Preception : It is Stench here ... A WUMPUS is here")
        is_alive = False
    elif
        perception   
        













def movement (dx,dy):
    global x,y,is_alive
    nx,ny = x+dx,y+dy
    if         
    
    
    
    
    
    












def grab_gold():
    global has_gold
    if world [x][y] == "Glitter":
        print("You Grabbed a Gold ! Return to [0,0]  to Win")
        has_gold = True
        world[x][y] = "Safe"
    else :
        print("There is no Gold Here")
def check_win():
    return has_gold and x == 0 and y ==0

def main():
    global is_alive
    print()
    print("*-----------------------------------------*")
    print()    