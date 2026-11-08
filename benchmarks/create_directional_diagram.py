"""Build the editable three-panel directional envelope optimization figure."""
import json
import math
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, ElementTree

root_dir = Path(__file__).resolve().parents[1]
root = Element('mxfile', {'host':'app.diagrams.net','version':'24.7.17'})
diagram = SubElement(root, 'diagram', {'name':'Directional envelope','id':'directional'})
model = SubElement(diagram,'mxGraphModel', {'dx':'1800','dy':'570','grid':'1','gridSize':'10',
    'page':'1','pageScale':'1','pageWidth':'1800','pageHeight':'570','background':'#ffffff'})
r = SubElement(model,'root'); SubElement(r,'mxCell',{'id':'0'}); SubElement(r,'mxCell',{'id':'1','parent':'0'})
serial=0

def vertex(text, x, y, w, h, style):
    global serial
    serial+=1
    c=SubElement(r,'mxCell',{'id':f'v{serial}','value':str(text),'style':style,'vertex':'1','parent':'1'})
    SubElement(c,'mxGeometry',{'x':str(x),'y':str(y),'width':str(w),'height':str(h),'as':'geometry'})
    return f'v{serial}'

text='text;html=1;strokeColor=none;fillColor=none;whiteSpace=wrap;align=center;verticalAlign=middle;fontFamily=Helvetica;fontColor=#25313b;'
cell='rounded=0;whiteSpace=wrap;html=1;align=center;verticalAlign=middle;fontFamily=Helvetica;fontColor=#25313b;strokeWidth=1.2;'

def txt(value,x,y,w,h,size=16,bold=False,color='#25313b',align='center'):
    return vertex(value,x,y,w,h,text+f'fontSize={size};fontStyle={1 if bold else 0};fontColor={color};align={align};')

def rect(x,y,w,h,fill,stroke='#c2d1d7',value='',size=14,bold=False):
    return vertex(value,x,y,w,h,cell+f'fillColor={fill};strokeColor={stroke};fontSize={size};fontStyle={1 if bold else 0};')

def edge(x1,y1,x2,y2,color='#617b8c',arrow=True,width=1.5):
    global serial
    serial+=1
    c=SubElement(r,'mxCell',{'id':f'e{serial}','edge':'1','parent':'1',
       'style':f'edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow={"block" if arrow else "none"};endFill=1;strokeColor={color};strokeWidth={width};'})
    g=SubElement(c,'mxGeometry',{'relative':'1','as':'geometry'})
    SubElement(g,'mxPoint',{'x':str(x1),'y':str(y1),'as':'sourcePoint'})
    SubElement(g,'mxPoint',{'x':str(x2),'y':str(y2),'as':'targetPoint'})

# The section and overall proportions mirror the existing maximum-envelope figure.
txt('Fast directional TIS envelope solver',0,9,1800,50,29,True)
edge(18,68,1782,68,'#c8d4d8',False,2)
edge(475,85,475,545,'#c8d4d8',False,2)
edge(1110,85,1110,545,'#c8d4d8',False,2)
txt('(a) Directional computation',10,83,455,35,21,True)
txt('(b) Fused per-voxel evaluation',480,83,625,35,21,True)
txt('(c) Real-head throughput',1120,83,665,35,21,True)

# Left: three corresponding input arrays feed the same voxel calculation.
txt('E1, E2, n ∈ Rᴺˣ³',22,130,230,27,17,True,align='left')
colors=[('#e9f3f8','#80adca'),('#fff3e3','#d6aa6e'),('#eee9f5','#aa90bc')]
for k,(name,y) in enumerate([('E1',200),('E2',300),('n',400)]):
    txt(name,18,y+23,30,25,17,True)
    fill,stroke=colors[k]
    for row in range(4):
        for col in range(3):
            rect(55+col*25,y+row*21,25,21,fill,stroke)
    edge(130,y+42,175,y+42,stroke,False)
edge(175,217,175,442,'#849aa8',False)
edge(175,217,205,217,'#849aa8')
txt('unit vectors',30,493,130,22,12,color='#526877')
rect(205,185,220,65,'#e7f3f7','#82b1c9','Project both fields',17,True)
rect(205,285,220,65,'#f2ebf6','#ad90bf','Absolute projections',17,True)
rect(205,385,220,65,'#e3f4ee','#78bdad','2 × minimum',17,True)
edge(315,250,315,285); edge(315,350,315,385)
txt('A[i] = 2 min(|E1[i] · n[i]|, |E2[i] · n[i]|)',40,520,400,25,13,True)

# Middle: explicit aligned columns, then projection and fused scalar output.
txt('Voxel',490,155,55,25,13,True,color='#526877')
for name,x in [('E1',552),('E2',615),('n',678),('Projection',760),('2 × min',918),('Output',1033)]:
    txt(name,x,153,75 if name in ('Projection','2 × min') else 52,27,14,True)
for row in range(4):
    y=198+row*68
    txt(str(row),495,y+4,36,29,14,True,color='#526877')
    for k,x in enumerate((548,611,674)):
        for col,axis in enumerate(('x','y','z')):
            fill,stroke=colors[k]
            rect(x+col*18,y,18,36,fill,stroke,axis,12)
    edge(728,y+18,756,y+18,'#679dbf')
    rect(758,y,125,36,'#edf5f5','#91b9b5','|p1|   &nbsp;  |p2|',13,True)
    edge(883,y+18,906,y+18,'#679dbf')
    rect(908,y,98,36,'#f2ebf6','#ad90bf','2 × min',13,True)
    edge(1006,y+18,1026,y+18,'#6dbbad')
    rect(1028,y,48,36,'#f6c879','#d0a05b','A',14,True)
txt('p1 = E1[i] · n[i]     p2 = E2[i] · n[i]',530,486,520,25,14,True,color='#526877')
txt('Independent rows: Numba, Metal and CUDA fuse each voxel\'s operations.',500,521,585,24,12,color='#526877')

# Right: measured public API rates from the current 1.33M real-field benchmark.
def rate(file, name):
    report=json.loads((root_dir/'benchmark_results'/file).read_text())
    rows=[x for x in report['results'] if x['dataset']=='real_head' and x['backend']==name]
    assert len(rows)==1
    return 1000/rows[0]['median_ms']
values=[rate('directional_mac_cpu.json','numpy'),rate('directional_mac_cpu.json','numba_parallel'),
        rate('directional_mac_gpu.json','torch_gpu'),rate('directional_mac_gpu.json','metal'),
        rate('directional_server_gpu.json','torch_gpu'),rate('directional_server_gpu.json','cupy')]
labels=['NumPy','Numba<br>10T','PyTorch<br>eager','Metal','PyTorch<br>eager','CuPy']
fills=['#aab5c3','#5a9dcb','#dcb2c6','#72bfb0','#dcb2c6','#72bfb0']
txt('1.33M voxels · FP32 · random directions · calls/s',1130,132,640,28,16,color='#526877')
left,right,bottom,top=1197,1770,450,200
def ycoord(value):
    return 420 - math.log10(value) * 55 if value >= 1 else bottom - value * 30
for tick in (0,1,10,100,1000,10000):
    y=ycoord(tick)
    edge(left,y,right,y,'#e1e7e9',False,1)
    txt(f'{tick:,}',1120,y-12,68,24,13,color='#526877',align='right')
edge(left,top,left,bottom,'#54616a',False,2); edge(left,bottom,right,bottom,'#54616a',False,2)
for i,(value,label,fill) in enumerate(zip(values,labels,fills)):
    x=1215+i*90
    y=ycoord(value)
    rect(x,y,52,bottom-y,fill,fill)
    txt(f'{value:.0f}',x-12,y-26,76,22,15,True)
    txt(label,x-15,456,82,48,13)
for left_i, right_i in ((0,1),(2,3),(4,5)):
    low, high = values[left_i], values[right_i]
    x = 1215 + left_i*90 + 71
    ylow, yhigh = ycoord(low), ycoord(high)
    edge(x, ylow+3, x, yhigh-3, '#354d5d', True, 2.2)
    if high / low < 4:
        txt(f'{high/low:.1f}×', x-31, yhigh-40, 62, 22, 14, True, color='#354d5d')
    else:
        txt(f'{high/low:.1f}×', x-62, (ylow+yhigh)/2-12, 57, 24, 14, True, color='#354d5d', align='right')
for label,x in [('M5 CPU',1205),('M5 GPU',1385),('RTX 2080 Ti',1565)]:
    txt(label,x,519,160,24,14,True,color='#526877')
path=root_dir/'benchmark_results/directional_optimization.drawio'
ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)
print(path)
