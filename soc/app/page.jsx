'use client'
import React from 'react'
import {motion} from 'framer-motion'
import {Canvas} from '@react-three/fiber'
import * as THREE from 'three'
import build from '../dashboard.mjs'
import data from '../arena.json'

function Sphere({vector,turn}){
 // The computational Z axis points upward in the viewer. Drag rotates only about Z.
 const v=new THREE.Vector3(vector[0],vector[2],-vector[1])
 const arrow=React.useMemo(()=>new THREE.ArrowHelper(undefined,undefined,1,0xedc16b,.09,.05),[])
 if(v.length()>.00001){
  arrow.setDirection(v.clone().normalize())
  arrow.setLength(v.length(),Math.min(.09,v.length()/2),.05)
 }
 return <Canvas frameloop="demand" camera={{position:[0,0,3.5],fov:44}} style={{pointerEvents:'none'}}>
  <group rotation={[.15,-turn,0]}>
   <mesh><sphereGeometry args={[1,24,16]}/><meshBasicMaterial color="#6de1c2" wireframe transparent opacity={.22}/></mesh>
   {v.length()>.00001&&<primitive object={arrow}/>}
   <mesh position={v}><sphereGeometry args={[.05]}/><meshBasicMaterial color="#edc16b"/></mesh>
  </group>
 </Canvas>
}
const Dashboard=build(React,data,motion.div,Sphere)
export default function Page(){return <div className="min-h-screen antialiased"><Dashboard/></div>}
