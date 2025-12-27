def water_jug_problem(jug1, jug2, target):
    start = (0, 0)
    visited = []
    Queue = []
    Queue.append((start, [start]))
    #store (current,path)
    while Queue:
        (x,y), path = Queue.pop(0)
        if x == target or y == target:
            print()
            print("Steps to reach target:")
            for step in path:
                print(step)
            return
        
        if(x,y) in visited:
                continue
        visited.append((x,y))
            #set of actions
        next_states = [(jug1,y),(x,jug2),(0,y),(x,0),(x - min(x,jug2 - y),y + min(x,jug2 - y)),(x + min(y,jug1 - x),y - min(y,jug1 - x))]
            
        for state in next_states:
            if state not in visited:
                Queue.append((state, path + [state]))
    print("No solution found")


print()
print("- : - Water Jug Problem - : -")
print()
    
j1 = int(input("Enter capacity of Jug 1: "))
j2 = int(input("Enter capacity of Jug 2: "))    
t = int(input("Enter the Target capacity to Find : "))
t = 2
water_jug_problem(j1, j2, t)
    
                    
            
        
    