"""Check exact FMU artifact and variable presence without running it."""
import argparse,hashlib,json
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
p=argparse.ArgumentParser();p.add_argument('fmu',type=Path);a=p.parse_args()
expected='158008fa3b635280a67dfed8bab5804d1f9a96d218b467dfebab77e5cbf8b86a'
actual=hashlib.sha256(a.fmu.read_bytes()).hexdigest()
with ZipFile(a.fmu) as z:
 xml=ET.fromstring(z.read('modelDescription.xml'));names={v.get('name') for v in xml.find('ModelVariables')}
required={'zon_reaTRooAir_y','fcu_reaFloSup_y','mod.fcu.supplyAir.h_outflow','mod.fcu.supplyAir.Xi_outflow[1]','fcu_oveFan_u','fcu_oveTSup_u'}
assert required<=names,required-names
assert actual==expected,('FMU differs from archived artifact',actual)
print(json.dumps({'sha256':actual,'variables_verified':True,'simulation_started':False}))
