import React from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import { startAppearance } from './appearance'
import './app.css'

startAppearance()

createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
)
