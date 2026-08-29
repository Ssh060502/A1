def A(a):
    if len(a) == 0:
        return []
    else:
        max = 0
        list =[]
        for i in a:
            if i > max:
                max = i
        list.append(max)
        a.remove(max)
        return list + A(a)

def main():
    a = [3,5,2,1,4]
    print(A(a))

    
        
        
