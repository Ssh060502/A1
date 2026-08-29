def A(a):
    if len(a) == 0:
        return []           
    else:
        max_val = 0
        pos = 0
        result = {}
        for i in range(len(a)):
            if a[i] > max_val:
                max_val = a[i]
                pos = i
        result[pos] = max_val
        a.remove(max_val)    
        return result + A(a) 
    
a = [3,5,2,1,4]
A(a)