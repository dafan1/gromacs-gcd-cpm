nat = 48
L = []
L.append("[ System ]")
L.append(" ".join(str(i) for i in range(1, nat + 1)))
L.append("[ first ]")
L.append(" ".join(str(i) for i in range(1, nat // 2 + 1)))
L.append("[ second ]")
L.append(" ".join(str(i) for i in range(nat // 2 + 1, nat + 1)))
open("index.ndx", "w").write("\n".join(L) + "\n")
print("wrote index.ndx")
