import fast
from fast import *
torch.set_num_threads(1)
m=model(glob.glob('../full_budget/original/*.pt')[0])
pts=np.load('../full_budget/A_evaluation_points.npz')
def altered(x,i):
 w,g,l,ok=geo(x,i);return w,g,l*(1+d*.01),ok
fast.geo=altered
for d in (-4,-2,-1,0,1,2,4):
 e=[err(evaluate(m,pts[f'test_x{i}'],i),pts[f'test_u{i}']) for i in range(7)]
 print(d,np.mean(e),e)
