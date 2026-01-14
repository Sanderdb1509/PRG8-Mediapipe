import { StrictMode, useState } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App.jsx'
import SimulatorPage from './SimulatorPage.jsx'

function Router() {
  const [currentPage, setCurrentPage] = useState('training')

  if (currentPage === 'simulator') {
    return <SimulatorPage onBack={() => setCurrentPage('training')} />
  }

  return <App onGoToSimulator={() => setCurrentPage('simulator')} />
}

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <Router />
  </StrictMode>,
)
