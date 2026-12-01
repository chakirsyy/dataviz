library(shiny)
library(dplyr)
library(tidyr)
library(ggplot2)
library(scales)
library(readr)

d <- read_csv2("ENTREES_ET_CATEGORIES_DE_PUBLIC.csv", show_col_types = FALSE)

d <- d %>%
  filter(!is.na(total)) %>%
  mutate(musee = paste0(nom_du_musee, " (", ville, ")")) %>%
  group_by(IDPatrimostat, musee, region, annee) %>%
  summarise(total = sum(total), .groups = "drop")

annees <- sort(unique(d$annee))
BLEU <- "#2166AC"
ORANGE <- "#B35806"
HAUTEUR <- "400px"   # même hauteur pour tous les graphiques (règle 22)

ui <- fluidPage(
  titlePanel("Fréquentation des musées de France"),
  sidebarLayout(
    sidebarPanel(
      width = 3,
      selectInput("region", "Région", c("Toutes", sort(unique(d$region)))),
      sliderInput("annee", "Année (musées et distribution)",
                  min = min(annees), max = max(annees), value = max(annees), step = 1, sep = "")
    ),
    mainPanel(
      tabsetPanel(
        tabPanel("Évolution",
                 sliderInput("periode", "Période", min = min(annees), max = max(annees),
                             value = range(annees), step = 1, sep = ""),
                 plotOutput("evolution", height = HAUTEUR)),
        tabPanel("Top musées",
                 sliderInput("n", "Nombre de musées", 5, 30, 10),
                 plotOutput("top", height = HAUTEUR)),
        tabPanel("Distribution",
                 sliderInput("classes", "Nombre de classes", 5, 60, 25),
                 plotOutput("histo", height = HAUTEUR)),
        tabPanel("Variation par région",
                 fluidRow(
                   column(6, selectInput("ref", "Année de départ", annees, selected = 2019)),
                   column(6, selectInput("arrivee", "Année d'arrivée", annees, selected = max(annees)))),
                 plotOutput("variation", height = HAUTEUR)),
        tabPanel("Résultats",
                 h4("Interprétation"),
                 tags$ul(
                   tags$li("Le Covid a fait chuter la fréquentation de 64 % entre 2019 et 2020."),
                   tags$li("En 2024, les mêmes musées sont à +8 % par rapport à 2019 : le niveau d'avant crise est retrouvé."),
                   tags$li("La reprise est inégale selon les régions (de -7 % pour la Nouvelle-Aquitaine à +17 % pour les Pays de la Loire)."),
                   tags$li("La fréquentation est très concentrée : les 10 premiers musées font 45 % des entrées en 2024, alors que la médiane est d'environ 15 000 entrées par musée."),
                   tags$li("Limite : tous les musées ne répondent pas chaque année. Les comparaisons sont donc faites sur les musées présents toutes les années.")
                 ))
      )
    )
  )
)



server <- function(input, output) {
  
  # données filtrées par région
  dr <- reactive({
    if (input$region == "Toutes") d else filter(d, region == input$region)
  })
  
  # 1. courbe : évolution du total 
  output$evolution <- renderPlot({
    x <- dr() %>% filter(annee >= input$periode[1], annee <= input$periode[2])
    nb_annees <- n_distinct(x$annee)
    ids <- x %>% filter(total > 0) %>%
      group_by(IDPatrimostat) %>% summarise(k = n_distinct(annee)) %>%
      filter(k == nb_annees) %>% pull(IDPatrimostat)
    x <- x %>% filter(IDPatrimostat %in% ids) %>%
      group_by(annee) %>% summarise(millions = sum(total) / 1e6)
    ggplot(x, aes(annee, millions)) +
      geom_line(color = BLEU, linewidth = 1.2) +
      geom_point(color = BLEU, size = 3) +
      scale_x_continuous(breaks = x$annee) +
      expand_limits(y = 0) +
      labs(title = "Entrées totales par année (musées présents toutes les années)",
           x = NULL, y = "Millions d'entrées")
  })
  
  # 2. barres : top des musées 
  output$top <- renderPlot({
    x <- dr() %>% filter(annee == input$annee) %>%
      arrange(desc(total)) %>% head(input$n)
    ggplot(x, aes(reorder(musee, total), total / 1e6)) +
      geom_col(fill = BLEU) +
      coord_flip() +
      labs(title = paste("Musées les plus fréquentés en", input$annee),
           x = NULL, y = "Millions d'entrées")
  })
  
  # 3. histogramme
  output$histo <- renderPlot({
    x <- dr() %>% filter(annee == input$annee, total > 0)
    ggplot(x, aes(total)) +
      geom_histogram(bins = input$classes, fill = BLEU, color = "white") +
      scale_x_log10(labels = label_number(big.mark = " ")) +
      labs(title = paste("Répartition des musées selon leurs entrées en", input$annee),
           x = "Entrées annuelles (échelle logarithmique)", y = "Nombre de musées")
  })
  
  # 4. barres divergentes 
  output$variation <- renderPlot({
    req(input$ref != input$arrivee)
    ref <- as.character(input$ref)
    arr <- as.character(input$arrivee)
    x <- d %>%
      filter(annee %in% c(input$ref, input$arrivee)) %>%
      select(IDPatrimostat, region, annee, total) %>%
      pivot_wider(names_from = annee, values_from = total) %>%
      rename(depart = all_of(ref), arrivee = all_of(arr)) %>%
      filter(!is.na(depart), !is.na(arrivee), depart > 0, arrivee > 0) %>%
      group_by(region) %>%
      summarise(n = n(), variation = sum(arrivee) / sum(depart) - 1) %>%
      filter(n >= 5) %>%
      mutate(sens = ifelse(variation >= 0, "Hausse", "Baisse"))
    ggplot(x, aes(reorder(region, variation), variation, fill = sens)) +
      geom_col() +
      geom_hline(yintercept = 0, linewidth = 1) +
      coord_flip() +
      scale_fill_manual(values = c(Hausse = BLEU, Baisse = ORANGE)) +
      scale_y_continuous(labels = percent) +
      labs(title = paste("Variation des entrées par région,", ref, "→", arr),
           x = NULL, y = "Variation", fill = NULL)
  })
}

shinyApp(ui, server)