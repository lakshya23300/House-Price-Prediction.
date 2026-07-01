from setuptools import find_packages,setup
from typing import List
E_DOT='-e .'
def get_requirements(file_path:str)->List[str]:
    '''
    this function returns the list of requiremts that is all the libraries requried
    '''
    requirements=[]
    with open(file_path) as file_obj:
        requirements=file_obj.readlines()
        requirements=[req.replace("\n","") for req in requirements]
        if E_DOT in requirements:
            requirements.remove(E_DOT)
    return requirements
    
    

 
setup(
    name='mlproject',
    version='0.0.1',
    author='digvijay',
    author_email='digvijay21251@iiitd.ac.in',
    packages=find_packages(),
    install_requires=get_requirements('requirements.txt')
    
)
