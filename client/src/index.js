import './style.css';
import {
    HTTPService
} from "./services/http.service";

import React from "react";
import { createRoot } from "react-dom/client";
import Home from "./components/views/home/home";

const container = document.getElementById("root");
const root = createRoot(container);
root.render(<Home />);

HTTPService.get({
    endpoint: 'api/v1/init-agent'
})
