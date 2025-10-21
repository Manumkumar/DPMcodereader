#wp = ['p','y','t','h','o','n']
#print(wp)
import time
start = time.time()
#text = "hello world".replace(" ","")
text="Python does not have a built-in string method named includes() like some other programming languages (e.g., JavaScript). However, similar functionality can be achieved using the in operator or the find() method."
if text:
    text = text.replace(" ","")
wp = [i  for i in text]
print(wp)
taken  =  time.time() - start
print (f"time taken = {taken:.6f} seconds")



para = "it is a sunny day"
if para.includes("sunny"):
    print("true")
else:
    print("no")
